import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.functional import max_pool2d


torch._dynamo.config.capture_scalar_outputs = True


class Network(nn.Module):
    GRID_SIZE = 24
    DEFAULT_HISTORY_SIZE = 7
    DEFAULT_BATCH_SIZE = 1

    def __init__(
        self,
        lr: float = 1e-4,
        n_steps: int = 100000,
        repeats: list[int] = [2, 2, 1, 1],
        channel_sequence: list[int] = [192, 224, 256, 256],
        compile: bool = False,
        history_size: int = DEFAULT_HISTORY_SIZE,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ):
        super().__init__()
        self.lr = lr
        self.n_steps = n_steps
        self.history_size = history_size
        self.batch_size = batch_size
        self.n_channels = 23 + 2 * self.history_size
        self.device=torch.device("cpu")
        self.backbone = Pyramid(self.n_channels, repeats, channel_sequence)
        final_channels = channel_sequence[0]

        self.value_head = nn.Sequential(
            Pyramid(final_channels, [], []),
            nn.Conv2d(final_channels, 1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(24 * 24, 1),
        )

        self.policy_head = nn.Sequential(
            Pyramid(final_channels, [2], [final_channels]),
            nn.Conv2d(final_channels, 9, kernel_size=3, padding=1),
        )

        self.action_loss = nn.CrossEntropyLoss()

        if compile:
            self.backbone = torch.compile(self.backbone, fullgraph=True, dynamic=False)
            self.policy_head = torch.compile(self.policy_head, fullgraph=True, dynamic=False)
            self.value_head = torch.compile(self.value_head, fullgraph=True, dynamic=False)

    def normalize_observations(self, obs):
        timestep_normalize = 300
        army_normalize = 250
        land_normalize = 100

        # Combine all army-related normalizations into one operation
        # This includes: first 4 channels, army counts (18, 20), and history stacks (21+)
        obs[:, [0, 1, 2, 3, 18, 20] + list(range(22, obs.shape[1])), :, :] /= army_normalize

        # Timestep normalization
        obs[:, 14, :, :] /= timestep_normalize

        # Land count normalization
        obs[:, [17, 19], :, :] /= land_normalize

        return obs

    def prepare_masks(self, direction_mask):
        direction_mask = 1 - direction_mask.permute(0, 3, 1, 2)
        pad_h = 24 - direction_mask.shape[2]
        pad_w = 24 - direction_mask.shape[3]
        mask = F.pad(direction_mask, (0, pad_w, 0, pad_h), mode="constant", value=1)

        # We now need to extend the direction mask for 9 directions (4 full army, 4 half army, 1 pass)
        # Duplicate the first 4 channels (UP, DOWN, LEFT, RIGHT) for half-army moves
        # The last channel is for PASS
        full_mask = mask[:, :4, :, :]  # First 4 channels (UP, DOWN, LEFT, RIGHT)
        half_mask = mask[:, :4, :, :]  # Duplicate for half-army moves
        zero_layer = torch.ones(mask.shape[0], 1, 24, 24).to(self.device)  # PASS layer

        direction_mask = torch.cat((full_mask, half_mask, zero_layer), dim=1)
        direction_mask = direction_mask * -1e9

        return direction_mask

    def forward(self, obs, mask, action=None):
        obs = self.normalize_observations(obs.float())
        mask = self.prepare_masks(mask.float())

        # Use no_grad for backbone computation since it's frozen
        with torch.no_grad():
            representation = self.backbone(obs)

        value = self.value_head(representation).flatten()
        action_logits = self.policy_head(representation) + mask

        # Prepare flattened logits for categorical distribution
        action_logits_flat = action_logits.view(action_logits.shape[0], 9, -1)
        combined_logits = action_logits_flat.reshape(action_logits.shape[0], -1)
        action_dist = torch.distributions.Categorical(logits=combined_logits)

        if action is None:
            # Sample action
            combined_idx = action_dist.sample()
            # combined_idx = torch.argmax(combined_logits, dim=1)

            # Convert combined index to action components
            direction = combined_idx // (24 * 24)
            position = combined_idx % (24 * 24)
            i, j = position // 24, position % 24

            # Determine action type
            is_half_army = (direction >= 4) & (direction < 8)
            is_pass = direction == 8

            # Create standardized action format
            final_direction = torch.where(
                is_pass, torch.full_like(direction, 8), torch.where(is_half_army, direction - 4, direction)
            )

            # Create action tensor: [is_pass, i, j, direction, is_half_army]
            action = torch.stack(
                [
                    is_pass.float(),  # Directly use is_pass instead of zeros + update
                    i.float(),
                    j.float(),
                    final_direction.float(),
                    is_half_army.float(),
                ],
                dim=1,
            )
        else:
            # Calculate combined index from existing action
            target_i, target_j = action[:, 1], action[:, 2]
            target_direction, is_half_army = action[:, 3], action[:, 4]

            adjusted_direction = torch.where(
                target_direction < 4, target_direction + 4 * is_half_army, torch.full_like(target_direction, 8)
            )

            combined_idx = adjusted_direction * 24 * 24 + target_i * 24 + target_j

        # Calculate log probability and entropy
        logprob = action_dist.log_prob(combined_idx)
        entropy = action_dist.entropy()

        return action, value, logprob, entropy

    def predict(self, obs, mask, postprocess=False):
        if postprocess:
            return self.postprocess_action(obs, mask)
        obs = self.normalize_observations(obs)
        direction_mask = self.prepare_masks(mask)

        x = self.backbone(obs)
        value = self.value_head(x)
        direction = self.policy_head(x) + direction_mask

        # Reshape direction to [batch, 9, 24*24]
        direction_flat = direction.view(direction.shape[0], 9, -1)

        # Create a tensor of shape [batch, 9*24*24] containing all possible square+direction combinations
        combined_logits = direction_flat.reshape(direction.shape[0], -1)

        # Get the argmax index from combined logits
        combined_idx = torch.argmax(combined_logits, dim=1)
        # action_dist = torch.distributions.Categorical(logits=combined_logits)
        # combined_idx = action_dist.sample()

        # Extract direction and position from combined index
        # combined_idx = (direction * 24 * 24) + (i * 24) + j
        adjusted_direction = combined_idx // (24 * 24)  # Integer division to get direction
        position = combined_idx % (24 * 24)  # Remainder gives position
        i, j = position // 24, position % 24

        # Determine if it's a half-army move and the direction
        is_half_army = (adjusted_direction >= 4) & (adjusted_direction < 8)
        is_pass = adjusted_direction == 8

        # Convert back to the original direction format (0-3 for directions, 4 for pass)
        final_direction = torch.where(
            is_pass,
            torch.full_like(adjusted_direction, 8),  # Pass is direction 4
            torch.where(
                is_half_army,
                adjusted_direction - 4,  # Half army directions (4-7) -> (0-3)
                adjusted_direction,  # Full army directions (0-3) stay the same
            ),
        )

        # Create action tensor with shape [batch_size, 5]
        zeros = torch.zeros_like(i, dtype=torch.float)
        action = torch.stack([zeros, i, j, final_direction, is_half_army.long()], dim=1)
        action[action[:, 3] == 8, 0] = 1  # pass action

        return action, value

    def postprocess_action(self, obs, mask, top_k=15):
        """
        Post-process model prediction by choosing among top-k actions based on army counts.
        Only selects actions where the source cell has at least 2 more armies than the destination.
        Processes only the first element (index 0) for single instance inference.

        Args:
            obs: Raw unnormalized observation
            mask: Action mask
            top_k: Number of top actions to consider

        Returns:
            Selected action and value
        """
        # Get unnormalized army counts from the first channel of observation (first element only)
        army_counts = obs[0, 0, :, :]

        # Prepare mask and get logits (use only first element)
        processed_obs = self.normalize_observations(obs.clone())
        direction_mask = self.prepare_masks(mask)

        x = self.backbone(processed_obs)
        value = self.value_head(x)[0]  # Get value for first element only
        logits = self.policy_head(x) + direction_mask

        # Convert to flat format for first element only
        logits_flat = logits[0].view(9, -1)
        combined_logits = logits_flat.reshape(-1)

        # Get top-k actions
        topk_values, topk_indices = torch.topk(combined_logits, k=top_k, dim=0)

        # Direction mapping: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
        # Row changes: [-1, 1, 0, 0]
        # Column changes: [0, 0, -1, 1]
        dir_to_offset = torch.tensor(
            [
                [-1, 0],  # UP
                [1, 0],  # DOWN
                [0, -1],  # LEFT
                [0, 1],  # RIGHT
            ],
            device=obs.device,
        )

        valid_action_found = False

        # Try each action in order of priority
        for idx in topk_indices:
            # Extract direction and position
            adjusted_direction = idx.item() // (24 * 24)
            position = idx.item() % (24 * 24)
            i, j = position // 24, position % 24

            # If it's a pass action, accept it immediately
            if adjusted_direction == 8:
                is_pass = True
                is_half_army = False
                final_direction = 8
                valid_action_found = True
            else:
                is_pass = False
                is_half_army = (adjusted_direction >= 4) and (adjusted_direction < 8)
                final_direction = adjusted_direction - 4 if is_half_army else adjusted_direction

                # Skip if final_direction is out of bounds
                if final_direction >= 4:
                    continue

                # Get source army count
                source_count = army_counts[i, j].item()

                # Calculate destination coordinates
                di, dj = dir_to_offset[final_direction]
                dest_i, dest_j = i + di, j + dj

                # Get destination army count
                dest_count_enemy = obs[0, 3, dest_i, dest_j].item()
                iscity = obs[0, 7, dest_i, dest_j].item()
                
                if not (iscity and source_count - dest_count_enemy < 2):
                    valid_action_found = True

            if valid_action_found:
                # Create action tensor: [is_pass, i, j, direction, is_half_army]
                action = torch.tensor(
                    [float(is_pass), float(i), float(j), float(final_direction), float(is_half_army)], device=obs.device
                )
                break

        # If no valid action found, just use the top action
        if not valid_action_found:
            idx = topk_indices[0].item()
            adjusted_direction = idx // (24 * 24)
            position = idx % (24 * 24)
            i, j = position // 24, position % 24

            is_half_army = (adjusted_direction >= 4) and (adjusted_direction < 8)
            is_pass = adjusted_direction == 8

            final_direction = 8 if is_pass else (adjusted_direction - 4 if is_half_army else adjusted_direction)

            action = torch.tensor(
                [float(is_pass), float(i), float(j), float(final_direction), float(is_half_army)], device=obs.device
            )

        # Add batch dimension of 1 to match expected output format
        action = action.unsqueeze(0)
        value = value.unsqueeze(0)

        return action, value


class Pyramid(nn.Module):
    def __init__(
        self,
        input_channels: int = 55,
        stage_blocks: list[int] = [2, 2, 2],
        stage_channels: list[int] = [256, 320, 384],
    ):
        super().__init__()
        # First convolution to adjust input channels
        first_channels = 256 if stage_channels == [] else stage_channels[0]
        self.first_conv = nn.Sequential(
            nn.Conv2d(input_channels, first_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        # Encoder stages
        self.encoder_stages = nn.ModuleList()
        self.skip_connections = []

        skip_channels = []

        for i in range(len(stage_blocks)):
            stage = nn.ModuleList()
            for j in range(stage_blocks[i]):
                in_channels = stage_channels[i - 1] if j == 0 and i > 0 else stage_channels[i]
                out_channels = stage_channels[i]
                stage.append(ConvResBlock(in_channels, out_channels))
                skip_channels.append(in_channels)
            if i < len(stage_blocks) - 1:  # Downsample
                channels = stage_channels[i]
                stage.append(ConvResBlock(channels, channels, stride=2))
                skip_channels.append(channels)
            self.encoder_stages.append(stage)

        # Decoder stages
        self.decoder_stages = nn.ModuleList()

        for i in range(len(stage_blocks) - 1, -1, -1):
            stage = nn.ModuleList()
            for j in range(stage_blocks[i]):
                in_channels = stage_channels[i + 1] if j == 0 and i < len(stage_blocks) - 1 else stage_channels[i]
                out_channels = stage_channels[i]
                stage.append(DeconvResBlock(in_channels, out_channels, skip_channels.pop()))
            if i > 0:  # Upsample
                channels = stage_channels[i]
                stage.append(DeconvResBlock(channels, channels, skip_channels.pop(), stride=2))
            self.decoder_stages.append(stage)

    def forward(self, x):
        skip_connections = []
        x = self.first_conv(x)
        for stage in self.encoder_stages:
            for block in stage:
                skip_out, x = block(x)
                skip_connections.append(skip_out)
        for stage in self.decoder_stages:
            for block in stage:
                skip_in = skip_connections.pop()
                x = block(x, skip_in)
        return x


class ConvResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, 3, stride=stride, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_channels // 2, out_channels, 3, padding=1),
            nn.ReLU(),
        )
        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride)

    def forward(self, x):
        skip_out = x
        x = self.conv(x) + self.residual_conv(x)
        return skip_out, x


class DeconvResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, skip_channels: int, stride: int = 1):
        super().__init__()
        self.stride = stride

        if stride == 2:
            self.conv1 = nn.Sequential(
                nn.ConvTranspose2d(
                    in_channels,
                    out_channels // 2,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    output_padding=1,
                ),
                nn.ReLU(),
            )
            self.residual_conv = nn.ConvTranspose2d(in_channels, out_channels, 1, stride=stride, output_padding=1)
        else:
            self.conv1 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels // 2, 3, stride=stride, padding=1),
                nn.ReLU(),
            )
            self.residual_conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride)

        self.skip_conv = nn.Conv2d(
            skip_channels,
            out_channels // 2,
            kernel_size=1,
            stride=1,
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels // 2, out_channels, 3, padding=1),
            nn.ReLU(),
        )

    def forward(self, x, skip_in):
        skip = self.residual_conv(x)
        skip_in = self.skip_conv(skip_in)

        x = self.conv1(x)
        x = x + skip_in
        x = self.conv2(x)
        x = x + skip

        return x
