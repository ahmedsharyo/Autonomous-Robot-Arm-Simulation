from pathlib import Path
import argparse
import yaml
from src.robot_arm.simulation import ArmSimulation
from src.robot_arm.visualization import record_scene

def main():
    parser=argparse.ArgumentParser(description='Record a robot arm simulation.')
    parser.add_argument('--config',default='configs/default.yaml')
    parser.add_argument('--backend',choices=('cpu','gpu'),help='Override the rendering backend from the config.')
    args=parser.parse_args()
    config=yaml.safe_load(Path(args.config).read_text())
    simulation=config.get('simulation',{})
    rendering=simulation.get('rendering',{})
    p=Path('results/videos/robot_arm_demo.mp4');p.parent.mkdir(parents=True,exist_ok=True)
    record_scene(ArmSimulation(timestep=simulation.get('timestep')),p,
                 backend=args.backend or rendering.get('backend','cpu'),
                 device_id=int(rendering.get('device_id',0)))
    print(p)
if __name__=='__main__': main()
