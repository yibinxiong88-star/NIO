classdef FourierOperator2dLayer ...
        < nnet.layer.Layer & nnet.layer.Formattable

    properties
        InChannels
        OutChannels
        Modes
        ApplyActivation
    end

    properties (Learnable)
        % All trainable parameters are real-valued. The real and imaginary
        % parts of spectral weights are stored separately to avoid complex
        % learnable parameters and complex gradients reaching activations.
        WeightTopReal
        WeightTopImag
        WeightBottomReal
        WeightBottomImag
        WeightLocal
        Bias
    end

    methods
        function layer = FourierOperator2dLayer( ...
                inChannels, outChannels, modes, name, applyActivation)

            if nargin < 5
                applyActivation = true;
            end

            layer.Name = char(name);
            layer.Description = "Real-output 2-D Fourier Neural Operator block";
            layer.InChannels = inChannels;
            layer.OutChannels = outChannels;
            layer.Modes = modes;
            layer.ApplyActivation = logical(applyActivation);

            m1 = modes(1);
            m2 = modes(2);
            scale = 1 / sqrt(inChannels * outChannels);

            layer.WeightTopReal = gpuArray(single( ...
                randn(outChannels, inChannels, m1, m2) * scale));
            layer.WeightTopImag = gpuArray(single( ...
                randn(outChannels, inChannels, m1, m2) * scale));
            layer.WeightBottomReal = gpuArray(single( ...
                randn(outChannels, inChannels, m1, m2) * scale));
            layer.WeightBottomImag = gpuArray(single( ...
                randn(outChannels, inChannels, m1, m2) * scale));

            localScale = sqrt(2 / (inChannels + outChannels));
            layer.WeightLocal = gpuArray(single( ...
                randn(outChannels, inChannels) * localScale));
            layer.Bias = gpuArray(zeros(outChannels, 1, "single"));
        end

        function Z = forward(layer, X)
            Z = applyOperator(layer, X);
        end

        function Z = predict(layer, X)
            Z = applyOperator(layer, X);
        end
    end

    methods (Access = private)
        function Z = applyOperator(layer, X)
            % The feature field entering FNO is required to be real.
            X = real(stripdims(X));

            H = size(X, 1);
            W = size(X, 2);
            Cin = size(X, 3);
            B = size(X, 4);
            Cout = layer.OutChannels;

            if Cin ~= layer.InChannels
                error("FNO:ChannelMismatch", ...
                    "Input channel count does not match FNO InChannels.");
            end

            % Limit retained modes to valid non-overlapping frequency rows.
            m1 = min(layer.Modes(1), floor(H / 2));
            m2 = min(layer.Modes(2), floor(W / 2));
            if m1 < 1 || m2 < 1
                error("FNO:InvalidModes", ...
                    "Input grid is too small for the selected modes.");
            end

            % 1) 2-D FFT. Split its complex values into real arrays before
            % applying all trainable spectral weights.
            Xf = fft(fft(X, [], 1), [], 2);

            % 2) Top/positive-frequency region.
            Xtop = Xf(1:m1, 1:m2, :, :);
            [YtopR, YtopI] = spectralMix(layer, Xtop, ...
                layer.WeightTopReal(:, :, 1:m1, 1:m2), ...
                layer.WeightTopImag(:, :, 1:m1, 1:m2), ...
                m1, m2, Cin, B);

            YtopR = padModes(layer, YtopR, H, W, Cout, B, m1, m2);
            YtopI = padModes(layer, YtopI, H, W, Cout, B, m1, m2);

            % 3) Bottom/negative-frequency region.
            Xbottom = Xf(end-m1+1:end, 1:m2, :, :);
            [YbottomR, YbottomI] = spectralMix(layer, Xbottom, ...
                layer.WeightBottomReal(:, :, 1:m1, 1:m2), ...
                layer.WeightBottomImag(:, :, 1:m1, 1:m2), ...
                m1, m2, Cin, B);

            YbottomR = padBottomModes(layer, YbottomR, H, W, Cout, B, m1, m2);
            YbottomI = padBottomModes(layer, YbottomI, H, W, Cout, B, m1, m2);

            % 4) Reconstruct the real part of IFFT(YfreqReal+i*YfreqImag)
            % entirely from real-valued branches:
            % real(IFFT(A+iB)) = real(IFFT(A)) - imag(IFFT(B)).
            YfreqR = YtopR + YbottomR;
            YfreqI = YtopI + YbottomI;

            tmpR = ifft(ifft(YfreqR, [], 2), [], 1);
            tmpI = ifft(ifft(YfreqI, [], 2), [], 1);
            Yspectral = real(tmpR) - imag(tmpI);

            % 5) Real-valued local 1-by-1 channel mixing.
            Xlocal = permute(X, [3, 1, 2, 4]);
            Xlocal = reshape(Xlocal, Cin, H * W * B);

            Wlocal = stripdims(layer.WeightLocal);
            Ylocal = Wlocal * Xlocal;
            Ylocal = reshape(Ylocal, Cout, H, W, B);
            Ylocal = permute(Ylocal, [2, 3, 1, 4]);

            bias = reshape(stripdims(layer.Bias), 1, 1, Cout, 1);
            Y = real(Yspectral + Ylocal + bias);

            % Avoid the built-in reluLayer here: the activation is applied
            % explicitly to the real-valued FNO output.
            if layer.ApplyActivation
                Y = max(Y, 0);
            end

            Z = dlarray(real(Y), "SSCB");
        end

        function [Yreal, Yimag] = spectralMix(layer, Xcrop, ...
                WeightReal, WeightImag, m1, m2, Cin, B)

            % Real/imaginary parts of the Fourier coefficients.
            Xr = permute(real(Xcrop), [3, 4, 1, 2]);
            Xi = permute(imag(Xcrop), [3, 4, 1, 2]);
            Xr = reshape(Xr, Cin, B, m1 * m2);
            Xi = reshape(Xi, Cin, B, m1 * m2);

            Wr = reshape(stripdims(WeightReal), ...
                layer.OutChannels, Cin, m1 * m2);
            Wi = reshape(stripdims(WeightImag), ...
                layer.OutChannels, Cin, m1 * m2);

            % Complex multiplication expanded into real-valued operations:
            % (Wr+iWi)(Xr+iXi) = (WrXr-WiXi) + i(WrXi+WiXr).
            Yr = pagemtimes(Wr, Xr) - pagemtimes(Wi, Xi);
            Yi = pagemtimes(Wr, Xi) + pagemtimes(Wi, Xr);

            Yr = reshape(Yr, layer.OutChannels, B, m1, m2);
            Yi = reshape(Yi, layer.OutChannels, B, m1, m2);
            Yreal = permute(Yr, [3, 4, 1, 2]);
            Yimag = permute(Yi, [3, 4, 1, 2]);
        end

        function Yfull = padModes(~, Ycrop, H, W, C, B, m1, m2)
            template = extractdata(Ycrop);
            tail = dlarray(zeros(H-m1, m2, C, B, "like", template));
            Yfull = cat(1, Ycrop, tail);
            right = dlarray(zeros(H, W-m2, C, B, ...
                "like", extractdata(Yfull)));
            Yfull = cat(2, Yfull, right);
        end

        function Yfull = padBottomModes(~, Ycrop, H, W, C, B, m1, m2)
            template = extractdata(Ycrop);
            top = dlarray(zeros(H-m1, m2, C, B, "like", template));
            Yfull = cat(1, top, Ycrop);
            right = dlarray(zeros(H, W-m2, C, B, ...
                "like", extractdata(Yfull)));
            Yfull = cat(2, Yfull, right);
        end
    end
end
