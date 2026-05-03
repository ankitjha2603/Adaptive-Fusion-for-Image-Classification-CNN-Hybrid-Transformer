configs = {
    "cifar10": {
        "batch_size": 128,
        "lr": 0.0002,
        "image_size": 32,
        "num_classes": 10,

        "embed_dim": 256,
        "num_heads": 8,
        "num_layers": 8,

        "cnn_out_channels": 64,
    },

    "stl10": {
        "batch_size": 64,
        "lr": 0.0002,
        "image_size": 96,
        "num_classes": 10,

        "embed_dim": 256,
        "num_heads": 8,
        "num_layers": 8,

        "cnn_out_channels": 64,
    }
}