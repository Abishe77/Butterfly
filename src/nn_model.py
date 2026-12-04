
import torch
import torch.nn as nn
import torch.nn.functional as F


class SensorEmbedding(nn.Module):

    def __init__(
        self,
        input_dim=6,
        embedding_dim=128
    ):
        super().__init__()

        self.projection = nn.Linear(
            input_dim,
            embedding_dim
        )

        self.normalization = nn.LayerNorm(
            embedding_dim
        )

        self.activation = nn.GELU()

    def forward(self, sensor_input):

        embedded = self.projection(sensor_input)

        embedded = self.normalization(embedded)

        embedded = self.activation(embedded)

        return embedded

class GeometryAwareSelfAttention(nn.Module):

    def __init__(
        self,
        embedding_dim=128,
        n_heads=4,
        geometry_hidden_dim=32
    ):
        super().__init__()

        if embedding_dim % n_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by number of heads"
            )

        self.embedding_dim = embedding_dim
        self.n_heads = n_heads
        self.head_dim = embedding_dim // n_heads

        self.query_projection = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.key_projection = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.value_projection = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.geometry_network = nn.Sequential(
            nn.Linear(3, geometry_hidden_dim),
            nn.GELU(),
            nn.Linear(geometry_hidden_dim, n_heads)
        )

        self.output_projection = nn.Linear(
            embedding_dim, embedding_dim
        )

    def forward(self, embedded, sensor_coordinates):

        batch_size, n_sensors, _ = embedded.shape

        # Construct Query, Key and Value.

        query = self.query_projection(embedded)
        key = self.key_projection(embedded)
        value = self.value_projection(embedded)

        # Divide features into multiple attention heads.

        query = query.reshape(
            batch_size, n_sensors,
            self.n_heads, self.head_dim
        ).transpose(1, 2)

        key = key.reshape(
            batch_size, n_sensors,
            self.n_heads, self.head_dim
        ).transpose(1, 2)

        value = value.reshape(
            batch_size, n_sensors,
            self.n_heads, self.head_dim
        ).transpose(1, 2)

        # Calculate content-based attention scores.

        scores = torch.matmul(
            query,
            key.transpose(-2, -1)
        )

        scores = scores / (self.head_dim ** 0.5)

        # Calculate relative displacement between sensor pairs.

        relative_positions = (
            sensor_coordinates.unsqueeze(2)
            - sensor_coordinates.unsqueeze(1)
        )

        # Convert relative geometry into per-head attention biases.

        geometry_bias = self.geometry_network(
            relative_positions
        )

        geometry_bias = geometry_bias.permute(
            0, 3, 1, 2
        )

        # Combine content and geometry.

        scores = scores + geometry_bias

        # Calculate attention weights.

        attention_weights = F.softmax(
            scores,
            dim=-1
        )

        # Gather information from Value representations.

        attended = torch.matmul(
            attention_weights,
            value
        )

        # Combine the attention heads.

        attended = attended.transpose(
            1, 2
        ).contiguous()

        attended = attended.reshape(
            batch_size,
            n_sensors,
            self.embedding_dim
        )

        output = self.output_projection(attended)

        return output, attention_weights


class TransformerEncoderBlock(nn.Module):

    def __init__(
        self,
        embedding_dim=128,
        n_heads=4,
        feedforward_dim=256
    ):
        super().__init__()

        self.attention = GeometryAwareSelfAttention(
            embedding_dim=embedding_dim,
            n_heads=n_heads
        )

        self.attention_norm = nn.LayerNorm(embedding_dim)

        self.feedforward = nn.Sequential(
            nn.Linear(embedding_dim, feedforward_dim),
            nn.GELU(),
            nn.Linear(feedforward_dim, embedding_dim)
        )

        self.feedforward_norm = nn.LayerNorm(embedding_dim)

    def forward(self, embedded, sensor_coordinates):

        # Self-attention and first residual connection.

        attended, attention_weights = self.attention(
            embedded,
            sensor_coordinates
        )

        embedded = self.attention_norm(
            embedded + attended
        )

        # Feed-forward network and second residual connection.

        processed = self.feedforward(embedded)

        output = self.feedforward_norm(
            embedded + processed
        )

        return output, attention_weights



class SensorEncoder(nn.Module):

    def __init__(
        self,
        input_dim=6,
        embedding_dim=128,
        n_heads=4,
        feedforward_dim=256,
        n_blocks=4
    ):
        super().__init__()

        self.embedding = SensorEmbedding(
            input_dim=input_dim,
            embedding_dim=embedding_dim
        )

        self.encoder_blocks = nn.ModuleList([
            TransformerEncoderBlock(
                embedding_dim=embedding_dim,
                n_heads=n_heads,
                feedforward_dim=feedforward_dim
            )
            for _ in range(n_blocks)
        ])

    def forward(self, sensor_input):

        sensor_coordinates = sensor_input[..., :3]

        embedded = self.embedding(sensor_input)

        attention_maps = []

        for block in self.encoder_blocks:

            embedded, attention_weights = block(
                embedded,
                sensor_coordinates
            )

            attention_maps.append(attention_weights)

        return embedded, attention_maps



class SpatialQueryEmbedding(nn.Module):

    def __init__(
        self,
        coordinate_dim=3,
        embedding_dim=128,
        hidden_dim=128
    ):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(coordinate_dim, hidden_dim),

            nn.GELU(),

            nn.Linear(hidden_dim, embedding_dim),

            nn.LayerNorm(embedding_dim),

            nn.GELU()
        )

    def forward(self, query_coordinates):

        return self.network(query_coordinates)



class GeometryAwareCrossAttention(nn.Module):

    def __init__(
        self,
        embedding_dim=128,
        n_heads=4,
        geometry_hidden_dim=32
    ):
        super().__init__()

        if embedding_dim % n_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by number of heads"
            )

        self.embedding_dim = embedding_dim
        self.n_heads = n_heads
        self.head_dim = embedding_dim // n_heads

        self.query_projection = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.key_projection = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.value_projection = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.geometry_network = nn.Sequential(
            nn.Linear(3, geometry_hidden_dim),
            nn.GELU(),
            nn.Linear(geometry_hidden_dim, n_heads)
        )

        self.output_projection = nn.Linear(
            embedding_dim, embedding_dim
        )

    def forward(
        self,
        query_embeddings,
        sensor_embeddings,
        query_coordinates,
        sensor_coordinates
    ):

        batch_size, n_queries, _ = query_embeddings.shape
        n_sensors = sensor_embeddings.shape[1]

        # Generate Q from spatial queries.

        query = self.query_projection(query_embeddings)

        # Generate K and V from encoded sensors.

        key = self.key_projection(sensor_embeddings)
        value = self.value_projection(sensor_embeddings)

        # Split into attention heads.

        query = query.reshape(
            batch_size, n_queries,
            self.n_heads, self.head_dim
        ).transpose(1, 2)

        key = key.reshape(
            batch_size, n_sensors,
            self.n_heads, self.head_dim
        ).transpose(1, 2)

        value = value.reshape(
            batch_size, n_sensors,
            self.n_heads, self.head_dim
        ).transpose(1, 2)

        # Calculate content-based attention scores.

        scores = torch.matmul(
            query,
            key.transpose(-2, -1)
        )

        scores = scores / (self.head_dim ** 0.5)

        # Calculate query-to-sensor relative displacement.

        relative_positions = (
            query_coordinates.unsqueeze(2)
            - sensor_coordinates.unsqueeze(1)
        )

        # Generate geometry bias for each attention head.

        geometry_bias = self.geometry_network(
            relative_positions
        )

        geometry_bias = geometry_bias.permute(
            0, 3, 1, 2
        )

        # Combine content and geometry.

        scores = scores + geometry_bias

        # Normalize attention across sensor locations.

        attention_weights = F.softmax(
            scores,
            dim=-1
        )

        # Gather sensor information for each query.

        attended = torch.matmul(
            attention_weights,
            value
        )

        # Merge attention heads.

        attended = attended.transpose(
            1, 2
        ).contiguous()

        attended = attended.reshape(
            batch_size,
            n_queries,
            self.embedding_dim
        )

        output = self.output_projection(attended)

        return output, attention_weights


class CrossAttentionDecoderBlock(nn.Module):

    def __init__(
        self,
        embedding_dim=128,
        n_heads=4,
        feedforward_dim=256
    ):
        super().__init__()

        self.cross_attention = GeometryAwareCrossAttention(
            embedding_dim=embedding_dim,
            n_heads=n_heads
        )

        self.attention_norm = nn.LayerNorm(embedding_dim)

        self.feedforward = nn.Sequential(
            nn.Linear(embedding_dim, feedforward_dim),
            nn.GELU(),
            nn.Linear(feedforward_dim, embedding_dim)
        )

        self.feedforward_norm = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        query_embeddings,
        sensor_embeddings,
        query_coordinates,
        sensor_coordinates
    ):

        # Cross-attention.

        attended, attention_weights = self.cross_attention(
            query_embeddings,
            sensor_embeddings,
            query_coordinates,
            sensor_coordinates
        )

        # First residual connection.

        query_embeddings = self.attention_norm(
            query_embeddings + attended
        )

        # Feed-forward processing.

        processed = self.feedforward(query_embeddings)

        # Second residual connection.

        output = self.feedforward_norm(
            query_embeddings + processed
        )

        return output, attention_weights


class SpatialDecoder(nn.Module):

    def __init__(
        self,
        coordinate_dim=3,
        embedding_dim=128,
        n_heads=4,
        feedforward_dim=256,
        n_blocks=2
    ):
        super().__init__()

        self.query_embedding = SpatialQueryEmbedding(
            coordinate_dim=coordinate_dim,
            embedding_dim=embedding_dim
        )

        self.decoder_blocks = nn.ModuleList([
            CrossAttentionDecoderBlock(
                embedding_dim=embedding_dim,
                n_heads=n_heads,
                feedforward_dim=feedforward_dim
            )
            for _ in range(n_blocks)
        ])

    def forward(
        self,
        query_coordinates,
        sensor_embeddings,
        sensor_coordinates
    ):

        query_embeddings = self.query_embedding(
            query_coordinates
        )

        attention_maps = []

        for block in self.decoder_blocks:

            query_embeddings, attention_weights = block(
                query_embeddings,
                sensor_embeddings,
                query_coordinates,
                sensor_coordinates
            )

            attention_maps.append(attention_weights)

        return query_embeddings, attention_maps



class CNNRefinement(nn.Module):

    def __init__(
        self,
        input_channels=128,
        hidden_channels=(64, 32),
        output_channels=3
    ):
        super().__init__()

        self.network = nn.Sequential(

            nn.Conv3d(
                input_channels,
                hidden_channels[0],
                kernel_size=3,
                padding=1
            ),

            nn.GroupNorm(8, hidden_channels[0]),

            nn.GELU(),

            nn.Conv3d(
                hidden_channels[0],
                hidden_channels[1],
                kernel_size=3,
                padding=1
            ),

            nn.GroupNorm(8, hidden_channels[1]),

            nn.GELU(),

            nn.Conv3d(
                hidden_channels[1],
                output_channels,
                kernel_size=3,
                padding=1
            )
        )

    def forward(self, decoded_queries):

        batch_size = decoded_queries.shape[0]

        # Restore the original spatial grid.
        # Flattened ordering is z, x, y.

        volume = decoded_queries.reshape(
            batch_size,
            15, 15, 15,
            128
        )

        # Conv3d expects (B, C, D, H, W).

        volume = volume.permute(
            0, 4, 1, 2, 3
        ).contiguous()

        predicted_field = self.network(volume)

        return predicted_field


class ButterflyReconstructor(nn.Module):

    def __init__(
        self,
        grid_size=15,
        embedding_dim=128,
        n_heads=4,
        feedforward_dim=256,
        encoder_blocks=4,
        decoder_blocks=2
    ):
        super().__init__()

        if grid_size != 15:
            raise ValueError(
                "CNNRefinement currently supports a 15x15x15 grid"
            )

        # 1. Encode the sparse sensor measurements
        self.sensor_encoder = SensorEncoder(
            input_dim=6,
            embedding_dim=embedding_dim,
            n_heads=n_heads,
            feedforward_dim=feedforward_dim,
            n_blocks=encoder_blocks
        )

        # 2. Decode sensor information at every spatial location
        self.spatial_decoder = SpatialDecoder(
            coordinate_dim=3,
            embedding_dim=embedding_dim,
            n_heads=n_heads,
            feedforward_dim=feedforward_dim,
            n_blocks=decoder_blocks
        )

        # 3. Refine the decoded representations into a velocity field
        self.cnn_refinement = CNNRefinement(
            input_channels=embedding_dim,
            output_channels=3
        )

        # Construct the complete 3D query grid.
        # Spatial axis order: z, x, y
        # Coordinate order: x, y, z

        z, x, y = torch.meshgrid(
            torch.linspace(0, 1, grid_size),
            torch.linspace(0, 1, grid_size),
            torch.linspace(0, 1, grid_size),
            indexing="ij"
        )

        query_coordinates = torch.stack(
            [x, y, z],
            dim=-1
        ).reshape(-1, 3)

        # Register as a buffer so it moves with the model
        # and is included in the model state dictionary.
        self.register_buffer(
            "query_coordinates",
            query_coordinates
        )

    def forward(
        self,
        sensor_input,
        return_attention=False
    ):

        batch_size = sensor_input.shape[0]

        # Extract sensor positions: (B, N, 3)
        sensor_coordinates = sensor_input[..., :3]

        # Encode sensor measurements
        sensor_embeddings, sensor_attention_maps = (
            self.sensor_encoder(sensor_input)
        )

        # Expand the spatial grid across the batch
        query_coordinates = (
            self.query_coordinates
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
        )

        # Decode information at all 3375 grid locations
        decoded_queries, decoder_attention_maps = (
            self.spatial_decoder(
                query_coordinates,
                sensor_embeddings,
                sensor_coordinates
            )
        )

        # Convert decoded representations into velocity fields
        predicted_field = self.cnn_refinement(
            decoded_queries
        )

        if return_attention:

            attention_maps = {
                "sensor": sensor_attention_maps,
                "decoder": decoder_attention_maps
            }

            return predicted_field, attention_maps

        return predicted_field

    


    
    



    
    
