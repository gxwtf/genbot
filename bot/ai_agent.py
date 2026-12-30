from typing import Optional, Tuple
import torch
import numpy as np
from torch.nn.functional import max_pool2d
from functools import wraps
import dataclasses
from .network import Network
from enum import Enum

class Direction(Enum):
    UP = (-1, 0)
    DOWN = (1, 0)
    LEFT = (0, -1)
    RIGHT = (0, 1)


DIRECTIONS = [Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT]

@dataclasses.dataclass
class Observation(dict):
    """
    We override some dictionary methods and subclass dict to allow the
    Observation object to be accessible in dictionary-style format,
    e.g. observation["armies"]. And to allow for providing a
    listing of the keys/attributes.
    These steps are necessary because PettingZoo & Gymnasium expect
    dictionary-like Observation objects, but we want the benefits of
    knowing the dictionaries' members which a dataclass/class provides.
    """

    armies: np.ndarray
    generals: np.ndarray
    cities: np.ndarray
    mountains: np.ndarray
    neutral_cells: np.ndarray
    owned_cells: np.ndarray
    opponent_cells: np.ndarray
    fog_cells: np.ndarray
    structures_in_fog: np.ndarray
    owned_land_count: int
    owned_army_count: int
    opponent_land_count: int
    opponent_army_count: int
    timestep: int
    priority: int = 0

    def __getitem__(self, attribute_name: str):
        return getattr(self, attribute_name)

    def keys(self):
        return dataclasses.asdict(self).keys()

    def values(self):
        return dataclasses.asdict(self).values()

    def items(self):
        return dataclasses.asdict(self).items()

    def pad_observation(self, pad_to: int) -> None:
        """
        Pads all the observation arrays to the specified size.

        Args:
            pad_to (int): The target size to pad to. Must be >= the current observation size.
        """
        assert pad_to >= max(self.armies.shape), "Can't pad to a smaller size than the original observation."

        h_pad = (0, pad_to - self.armies.shape[0])
        w_pad = (0, pad_to - self.armies.shape[1])

        # Regular zero padding for most arrays
        zero_pad_arrays = [
            "armies",
            "generals",
            "cities",
            "neutral_cells",
            "owned_cells",
            "opponent_cells",
            "fog_cells",
            "structures_in_fog",
        ]

        for array_name in zero_pad_arrays:
            setattr(self, array_name, np.pad(getattr(self, array_name), (h_pad, w_pad), "constant"))

        # Special case for mountains which are padded with ones
        self.mountains = np.pad(self.mountains, (h_pad, w_pad), "constant", constant_values=1)

    def as_tensor(self, pad_to: int | None = None) -> np.ndarray:
        """
        Returns a 3D tensor of shape (15, rows, cols). Suitable for neural nets.
        """
        if pad_to is not None:
            self.pad_observation(pad_to)
            shape = (pad_to, pad_to)
        else:
            shape = self.armies.shape

        return np.stack(
            [
                self.armies,
                self.generals,
                self.cities,
                self.mountains,
                self.neutral_cells,
                self.owned_cells,
                self.opponent_cells,
                self.fog_cells,
                self.structures_in_fog,
                np.ones(shape) * self.owned_land_count,
                np.ones(shape) * self.owned_army_count,
                np.ones(shape) * self.opponent_land_count,
                np.ones(shape) * self.opponent_army_count,
                np.ones(shape) * self.timestep,
                np.ones(shape) * self.priority,
            ],
            axis=0,
        )


class Action(np.ndarray):
    """
    Action objects walk & talk like typical numpy-arrays, but have a more descriptive and narrow interface.
    """

    def __new__(cls, to_pass: bool, row: int = 0, col: int = 0, direction: int | Direction = 0, to_split: bool = False):
        """
        Args:
            cls: This argument is automatically provided by Python and is the Action class.
            to_pass: Indicates whether the agent should pass/skip this turn i.e. do nothing. If to_pass is True,
                the other arguments, like row & col, are effectively ignored.
            row: The row the agent should move from. In the closed-interval: [0, (grid_height - 1)].
            col: The column the agent should move from. In the closed-interval: [0, (grid_width - 1)].
            direction: The direction the agent should move from the tile (row, col). Can either pass an enum-member
                of Directions or the integer representation of the direction, which is the relevant index into the
                config.DIRECTIONS array.
            to_split: Indicates whether the army in (row, col) should be split, then moved in direction.
        """
        if isinstance(direction, Direction):
            direction = DIRECTIONS.index(direction)

        # Note: np.array.view casts the np.array object to type cls, i.e. Action, without modifying
        # any of the arrays internal representation.
        action_array = np.array([to_pass, row, col, direction, to_split], dtype=np.int8).view(cls)
        return action_array

    def is_pass(self) -> bool:
        return self[0] == 1

    def is_split(self) -> bool:
        return self[4] == 1

    def __str__(self) -> str:
        if self.is_pass():
            return "Action(pass)"

        direction_str = DIRECTIONS[self[3]].name.lower()
        row, col = self[1], self[2]
        if self.is_split():
            return f"Action(split-move {direction_str} from ({row}, {col}))"
        return f"Action(move {direction_str} from ({row}, {col}))"

    def __repr__(self) -> str:
        return str(self)


def compute_valid_move_mask(observation: Observation) -> np.ndarray:
    """
    Return a mask of the valid moves for a given observation.

    A valid move originates from a cell the agent owns, has at least 2 armies on
    and does not attempt to enter a mountain nor exit the grid.

    A move is distinct from an action. A move only has 3 dimensions: (row, col, direction).
    Whereas an action also includes to_pass & to_split.

    Returns:
        np.ndarray: an NxNx4 array, where each channel is a boolean mask
        of valid actions (UP, DOWN, LEFT, RIGHT) for each cell in the grid.

        I.e. valid_action_mask[i, j, k] is 1 if action k is valid in cell (i, j).
    """
    height, width = observation.owned_cells.shape

    ownership_channel = observation.owned_cells
    more_than_1_army = (observation.armies > 1) * ownership_channel
    owned_cells_indices = np.argwhere(more_than_1_army)
    valid_action_mask = np.zeros((height, width, 4), dtype=bool)

    if np.sum(ownership_channel) == 0:
        return valid_action_mask

    # check if destination is road
    passable_cells = 1 - observation.mountains

    for channel_index, direction in enumerate(DIRECTIONS):
        destinations = owned_cells_indices + direction.value

        # check if destination is in grid bounds
        in_first_boundary = np.all(destinations >= 0, axis=1)
        in_height_boundary = destinations[:, 0] < height
        in_width_boundary = destinations[:, 1] < width
        destinations = destinations[in_first_boundary & in_height_boundary & in_width_boundary]

        # assert that every value is either 0 or 1 in passable cells
        passable_cell_indices = passable_cells[destinations[:, 0], destinations[:, 1]] == 1
        action_destinations = destinations[passable_cell_indices]

        # get valid action mask for a given direction
        valid_source_indices = action_destinations - direction.value
        valid_action_mask[valid_source_indices[:, 0], valid_source_indices[:, 1], channel_index] = 1.0

    return valid_action_mask


GRID_SIZE = 24
DEFAULT_HISTORY_SIZE = 7
DEFAULT_BATCH_SIZE = 1


def conditional_compile(func):
    """
    Decorator that applies torch.compile only for NeuroAgent and OnlineAgent,
    but not for SupervisedAgent
    """

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        # if isinstance(self, (NeuroAgent, OnlineAgent)):
        #     return torch.compile(func)(self, *args, **kwargs)
        return func(self, *args, **kwargs)

    return wrapper


class NeuroAgent:
    """
    Represents a neural network-based agent in the game.

    Attributes:
        network (Optional[torch.nn.Module]): The neural network model.
        id (str): Identifier for the agent.
        history_size (Optional[int]): Number of past states to consider.
        batch_size (Optional[int]): Batch size for processing.
        device (torch.device): Device to run the computations on.
    """

    def __init__(
        self,
        network: Optional[torch.nn.Module] = None,
        id: str = "Neuro",
        history_size: Optional[int] = DEFAULT_HISTORY_SIZE,
        batch_size: Optional[int] = DEFAULT_BATCH_SIZE,
        device: torch.device = torch.device("cpu"),
    ):
        """
        Initializes the NeuroAgent with the specified parameters.

        Args:
            network (Optional[torch.nn.Module]): The neural network model.
            id (str): Identifier for the agent.
            history_size (Optional[int]): Number of past states to consider.
            batch_size (Optional[int]): Batch size for processing.
            device (torch.device): Device to run the computations on.
        """
        # super().__init__(id)
        self.network = network
        self.history_size = history_size
        self.batch_size = batch_size
        self.n_channels = 23 + 2 * self.history_size
        self.device = device

        if self.network is not None:
            self.network.to(device)

        self.reset()

    @conditional_compile
    def reset(self):
        """
        Reset the agent's internal state.
        The state contains things that the agent remembers over time (positions of generals, etc.).
        """
        shape = (self.batch_size, 24, 24)
        history_shape = (self.batch_size, self.history_size, 24, 24)

        device = self.device
        self.army_stack = torch.zeros(history_shape, device=device)
        self.enemy_stack = torch.zeros(history_shape, device=device)
        self.last_army = torch.zeros(shape, device=device)
        self.last_enemy_army = torch.zeros(shape, device=device)
        self.cities = torch.zeros(shape, device=device).bool()
        self.generals = torch.zeros(shape, device=device).bool()
        self.mountains = torch.zeros(shape, device=device).bool()
        self.seen = torch.zeros(shape, device=device).bool()
        self.enemy_seen = torch.zeros(shape, device=device).bool()
        self.last_enemy_army_seen_value = torch.zeros(shape, device=device)
        self.last_enemy_army_seen_timestep = torch.zeros(shape, device=device)
        self.last_observation = torch.zeros((self.batch_size, self.n_channels, 24, 24), device=device)

    def reset_histories(self, obs: torch.Tensor):
        # When timestep of the observation is 0, we want to reset all data corresponding to given batch sample
        timestep_mask = obs[:, 13, 0, 0] == 0.0

        attributes_to_reset = [
            "army_stack",
            "enemy_stack",
            "last_army",
            "last_enemy_army",
            "seen",
            "enemy_seen",
            "cities",
            "generals",
            "mountains",
            "last_enemy_army_seen_value",
            "last_enemy_army_seen_timestep",
            "last_observation",
        ]

        for attr in attributes_to_reset:
            getattr(self, attr)[timestep_mask] = 0

    @conditional_compile
    def augment_observation(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Here the agent augments what it knows about the game with the new observation.
        This is then further used to make a decision.
        """
        armies = 0
        generals = 1
        cities = 2
        mountains = 3
        neutral_cells = 4
        owned_cells = 5
        opponent_cells = 6
        fog_cells = 7
        structures_in_fog = 8
        owned_land_count = 9
        owned_army_count = 10
        opponent_land_count = 11
        opponent_army_count = 12
        timestep = 13
        priority = 14

        self.reset_histories(obs)

        # Calculate current army states
        current_army = obs[:, armies, :, :] * obs[:, owned_cells, :, :]
        current_enemy_army = obs[:, armies, :, :] * obs[:, opponent_cells, :, :]

        # Update history stacks by shifting and adding new differences
        self.army_stack = torch.roll(self.army_stack, shifts=1, dims=1)
        self.enemy_stack = torch.roll(self.enemy_stack, shifts=1, dims=1)

        self.army_stack[:, 0, :, :] = current_army - self.last_army
        self.enemy_stack[:, 0, :, :] = current_enemy_army - self.last_enemy_army

        # Store current states for next iteration
        self.last_army = current_army
        self.last_enemy_army = current_enemy_army

        self.seen = torch.logical_or(
            self.seen,
            max_pool2d(obs[:, owned_cells, :, :], 3, 1, 1).bool(),
        )

        self.enemy_seen = torch.logical_or(
            self.enemy_seen,
            max_pool2d(obs[:, opponent_cells, :, :], 3, 1, 1).bool(),
        )

        enemy_armies = obs[:, armies, :, :] * obs[:, opponent_cells, :, :]
        # Update enemy_armies_seen where current enemy armies are non-zero
        self.last_enemy_army_seen_value = torch.where(enemy_armies > 0, enemy_armies, self.last_enemy_army_seen_value)
        self.last_enemy_army_seen_value += 0.01
        self.last_enemy_army_seen_timestep = torch.where(enemy_armies > 0, 0, self.last_enemy_army_seen_timestep)

        self.cities |= obs[:, cities, :, :].bool()
        self.cities |= obs[:, cities, :, :].bool()
        self.generals |= obs[:, generals, :, :].bool()
        self.mountains |= obs[:, mountains, :, :].bool()

        ones = torch.ones((self.batch_size, 24, 24)).to(self.device)
        channels = torch.stack(
            [
                obs[:, armies, :, :],
                obs[:, armies, :, :] * obs[:, owned_cells, :, :],
                obs[:, armies, :, :] * obs[:, opponent_cells, :, :],
                obs[:, armies, :, :] * obs[:, neutral_cells, :, :],
                self.seen,
                self.enemy_seen,  # enemy sight
                self.generals,
                self.cities,
                self.mountains,
                obs[:, neutral_cells, :, :],
                obs[:, owned_cells, :, :],
                obs[:, opponent_cells, :, :],
                obs[:, fog_cells, :, :],
                obs[:, structures_in_fog, :, :],
                obs[:, timestep, :, :] * ones,
                (obs[:, timestep, :, :] % 50) * ones / 50,
                obs[:, priority, :, :] * ones,
                obs[:, owned_land_count, :, :] * ones,
                obs[:, owned_army_count, :, :] * ones,
                obs[:, opponent_land_count, :, :] * ones,
                obs[:, opponent_army_count, :, :] * ones,
                self.last_enemy_army_seen_timestep,
                self.last_enemy_army_seen_value,
            ],
            dim=1,
        )
        army_stacks = torch.cat([self.army_stack, self.enemy_stack], dim=1)
        augmented_obs = torch.cat([channels, army_stacks], dim=1).float()
        self.last_observation = augmented_obs
        return augmented_obs

    @conditional_compile
    def act(self, obs, mask) -> Tuple[Action, float]:
        """
        Based on a new observation, augment the internal state and return an action.
        """
        if isinstance(obs, np.ndarray):
            obs = torch.from_numpy(obs).float().to(self.device)

        obs = obs.float().to(self.device)
        self.augment_observation(obs)
        mask = mask.float().to(self.device)

        with torch.no_grad():
            # action, logprob, _, value = self.network(self.last_observation, mask)
            action, value = self.network.predict(self.last_observation, mask, postprocess=True)

        # Sample from distributions instead of using argmax
        return action.cpu().numpy().astype(int), value.cpu().numpy().astype(float)


class OnlineAgent(NeuroAgent):
    def __init__(
        self,
        network: torch.nn.Module | None = None,
        id: str = "Neuro",
        history_size: int | None = DEFAULT_HISTORY_SIZE,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__(network, id, history_size, 1, device)
        self.name=id
        self.last_move = None

    def act(self, obs: Observation) -> Action:
        """
        Based on a new observation, augment the internal state and return an action.
        """
        obs.pad_observation(24)
        mask = torch.from_numpy(compute_valid_move_mask(obs)).unsqueeze(0)
        obs = torch.tensor(obs.as_tensor()).unsqueeze(0)
        action, value = super().act(obs, mask)
        # print(f"Agent {self.name} winrate:",value)
        action = action[0]
        self.last_move = action
        return action

    def precompile(self):
        """
        Precompile the agent to speed up inference.
        This is because when an agent plays first game, it would be idle for a while
        because it needs to compile the code.
        """
        self.reset()
        self.augment_observation(torch.zeros((1, 15, GRID_SIZE, GRID_SIZE)))
        shape = (GRID_SIZE, GRID_SIZE)
        obs = Observation(
            armies=np.zeros(shape),
            generals=np.zeros(shape),
            cities=np.zeros(shape),
            mountains=np.zeros(shape),
            neutral_cells=np.zeros(shape),
            owned_cells=np.zeros(shape),
            opponent_cells=np.zeros(shape),
            fog_cells=np.zeros(shape),
            structures_in_fog=np.zeros(shape),
            owned_land_count=0,
            owned_army_count=0,
            opponent_land_count=0,
            opponent_army_count=0,
            timestep=0,
            priority=0,
        )
        self.act(obs)
        # print("Precompiled the agent")

def load_fabric_checkpoint(path: str, batch_size: int = 1, mode: str = "base", eval_mode: bool = True,comp=True) -> OnlineAgent:
    """Load a trained agent from a Fabric checkpoint file.

    Args:
        path: Path to the Fabric checkpoint file
        batch_size: Batch size for the agent
        mode: Type of agent to create ("online", "supervised", or "base")
        eval_mode: Whether to put the model in evaluation mode

    Returns:
        NeuroAgent: Loaded agent ready for inference
    """
    device = torch.device("cpu")
    checkpoint = torch.load(path, map_location=device)

    # network = Network(channel_sequence=[192, 224, 256, 256], repeats=[2, 2, 1, 1], compile=True)
    network = Network(channel_sequence=[256, 256, 288, 288], repeats=[2, 2, 2, 1], compile=comp)


    # Extract the state dict from the checkpoint
    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            state_dict = checkpoint["model"]
            if hasattr(state_dict, "state_dict"):
                state_dict = state_dict.state_dict()
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            raise ValueError(f"Unexpected checkpoint format. Keys found: {checkpoint.keys()}")
    # else:
    # state_dict = checkpoint
    if not comp:
        keys_list = list(state_dict.keys())
        for key in keys_list:
            if 'orig_mod.' in key:
                deal_key = key.replace('_orig_mod.', '')
                state_dict[deal_key] = state_dict[key]
                del state_dict[key]
    # print(state_dict.keys())
    # print("*--------------------*")
    # print(network.state_dict().keys())
    # Filter and load the state dict
    
    network_keys = network.state_dict().keys()
    filtered_state_dict = {k: v for k, v in state_dict.items() if k in network_keys and k != "direction_loss.weight"}
    network.load_state_dict(filtered_state_dict)
    # torch.save(network.state_dict(), 'model_state_dict.pt')

    if eval_mode:
        network.eval()
    agent_id = path.split("/")[-1].split(".")[0]

    agent = OnlineAgent(network, id=agent_id, device=device)
    
    return agent
