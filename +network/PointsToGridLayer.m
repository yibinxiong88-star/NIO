classdef PointsToGridLayer < nnet.layer.Layer & nnet.layer.Formattable

    properties
        OutputSize
    end

    methods
        function layer = PointsToGridLayer(outputSize, name)
            layer.Name = char(name);
            layer.Description = "Reshape point features into a 2-D feature grid";
            layer.OutputSize = outputSize;
        end

        function Z = forward(layer, X)
            Z = convertToGrid(layer, X);
        end

        function Z = predict(layer, X)
            Z = convertToGrid(layer, X);
        end
    end

    methods (Access = private)
        function Z = convertToGrid(layer, X)
            X = stripdims(X);
            nPix = prod(layer.OutputSize);

            % Convert features to N-by-C, where N is pixel count.
            if size(X, 1) == nPix
                % Already N-by-C.
            elseif size(X, 2) == nPix
                X = X.';
            else
                error("PointsToGridLayer:SizeMismatch", ...
                    "Encoded point count does not match OutputSize.");
            end

            C = size(X, 2);
            X = reshape(X, layer.OutputSize(1), ...
                layer.OutputSize(2), C, 1);
            Z = dlarray(X, "SSCB");
        end
    end
end
