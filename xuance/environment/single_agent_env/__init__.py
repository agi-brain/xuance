from xuance.environment.single_agent_env.gym import Gym_Env
from xuance.environment.utils import EnvironmentDict
from xuance.common import Optional

REGISTRY_ENV: Optional[EnvironmentDict] = {
    "Classic Control": Gym_Env,
    "Box2D": Gym_Env,
    "MuJoCo": Gym_Env
}

try:
    from xuance.environment.single_agent_env.atari import Atari_Env
    REGISTRY_ENV['Atari'] = Atari_Env
except Exception as error:
    REGISTRY_ENV["Atari"] = str(error)

try:
    from xuance.environment.single_agent_env.minigrid import MiniGridEnv
    REGISTRY_ENV['MiniGrid'] = MiniGridEnv
except Exception as error:
    REGISTRY_ENV["MiniGrid"] = str(error)

try:
    from xuance.environment.single_agent_env.drones import Drone_Env
    REGISTRY_ENV['Drone'] = Drone_Env
except Exception as error:
    REGISTRY_ENV["Drone"] = str(error)

try:
    from xuance.environment.single_agent_env.metadrive import MetaDrive_Env
    REGISTRY_ENV['MetaDrive'] = MetaDrive_Env
except Exception as error:
    REGISTRY_ENV["MetaDrive"] = str(error)

try:
    from xuance.environment.single_agent_env.platform import PlatformEnv
    REGISTRY_ENV['Platform'] = PlatformEnv
except Exception as error:
    REGISTRY_ENV["Platform"] = str(error)

try:
    from xuance.environment.single_agent_env.citylearn import CityLearn_Env
    REGISTRY_ENV['CityLearn'] = CityLearn_Env
except Exception as error:
    REGISTRY_ENV["CityLearn"] = str(error)

try:
    from xuance.environment.single_agent_env.sumo import SUMO_Env
    REGISTRY_ENV['SUMO'] = SUMO_Env
except Exception as error:
    REGISTRY_ENV["SUMO"] = str(error)

try:
    from xuance.environment.single_agent_env.genesis_humanoid import GenesisHumanoidEnv
    REGISTRY_ENV['GenesisHumanoid'] = GenesisHumanoidEnv
except Exception as error:
    REGISTRY_ENV["GenesisHumanoid"] = str(error)

__all__ = [
    "REGISTRY_ENV",
]
