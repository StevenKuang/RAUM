import hydra
import torch
import warnings
import torch.multiprocessing as mp
import os
import yaml
from omegaconf import OmegaConf

from utils.common import MissionRecorder
from simulator import get_simulator
from mapping import get_mapper
from planning import get_planner
import shutil

warnings.simplefilter("ignore")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def remake_dir(path):

    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)
    
@hydra.main(
    version_base=None,
    config_path="./config",
    config_name="main",
)
def main(cfg):

    # set up mode config
    if cfg.debug:
        mission_recorder = None

    else:
        experiment_path = os.path.join(
            cfg.experiment.output_dir,
            cfg.scene.scene_name,
            str(cfg.experiment.exp_id),
            cfg.planner.planner_name,
        )
        remake_dir(experiment_path)

        # save experiment configuration
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        with open(f"{experiment_path}/exp_config.yaml", "w") as file:
            yaml.dump(cfg_dict, file)

        mission_recorder = MissionRecorder(experiment_path, cfg.experiment)

    # load components
    mapping_agent = get_mapper(cfg, device)
    simulator = get_simulator(cfg)
    planner = get_planner(cfg, device)

    mp.set_start_method("spawn")
    if cfg.use_gui:
        raise ValueError("this fork has no viewer: set use_gui=false")

    # load components to mapping module
    mapping_agent.load_recorder(mission_recorder)
    mapping_agent.load_simulator(simulator)
    mapping_agent.load_planner(planner)
    #add jxf
    mapping_agent.load_metric_processor(cfg)
    # mapping_agent.load_test_views("/home/xf/CVPR2026/RA-gs/dataset/replica/hotel0/test/images.txt")#for visualization

    # start mission
    mapping_agent.run()



if __name__ == "__main__":
    main()
