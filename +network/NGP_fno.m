function net = NGP_fno(args)
    arguments
        args.output_dims = 2;
        args.layers = 3;
        args.hash_level = 12;
        args.base_res = 16;
        args.high_res = 2048;
        args.bounding_box = [0, 0; 1, 1];
        args.feature_dim = 4;
        args.log2_hashmap_size = 21;
        args.Output_size = [256, 256];
        args.fno_width = 64;
        args.fno_modes = [16, 16];
    end

    % Coordinate input and multi-resolution hash encoding.
    layers = [
        featureInputLayer(2, "Name", "xyz-input");
        network.Hash_EncodeingLayer( ...
            "base_res", args.base_res, ...
            "high_res", args.high_res, ...
            "device", gpuDevice(), ...
            "bounding_box", args.bounding_box, ...
            "level", args.hash_level, ...
            "feature_len", args.feature_dim, ...
            "log2_hashmap_size", args.log2_hashmap_size);
        network.PointsToGridLayer( ...
            args.Output_size, "points-to-grid");
        convolution2dLayer(1, args.fno_width, ...
            "Padding", "same", "Name", "fno-lift")
    ];

    % FNO blocks. The hidden blocks include a real-valued ReLU operation
    % internally; no built-in reluLayer is used after complex FFT operations.
    for k = 1:args.layers
        blockName = sprintf("fno-block-%d", k);
        applyActivation = (k < args.layers);
        layers = [layers;
            network.FourierOperator2dLayer( ...
                args.fno_width, args.fno_width, ...
                args.fno_modes, blockName, applyActivation)];
    end

    % Project FNO features to two real-valued channels:
    % channel 1 = real(U0), channel 2 = imag(U0).
    layers = [layers;
        convolution2dLayer(1, args.output_dims, ...
            "Padding", "same", "Name", "fno-output")];

    % Initialize built-in convolution layers using a sample coordinate grid.
    H = args.Output_size(1);
    W = args.Output_size(2);
    [x, y] = meshgrid(linspace(0, 1, W), linspace(0, 1, H));
    exampleInput = dlarray( ...
        gpuArray(single([x(:), y(:)])), "BC");

    net = dlnetwork(layers, exampleInput);
end
