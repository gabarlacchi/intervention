import argparse
import os
import json
import time

from utils import DotDict, _setup_repro
from amazonecommerce_dataset import AmazonECommerceDataset
from custom_models import AdaptiveItemKNN_BPR
from orchestrator import Orchestrator

def main(args: argparse):
    json_config_path = args.json_config
    if not os.path.exists(json_config_path):
        raise Exception(f"JSON config file not found")

    with open(json_config_path, 'r') as f:
        config = json.load(f)

    config = DotDict(config)

    if config.dataset == "amazon_ecommerce":
        dataset = AmazonECommerceDataset(config=config)
        dataset.setup()
        dataset._to_recbole(df=dataset.unrolled_dataset_total) # Eval method set up here too
        orch = Orchestrator(config=config, dataset=dataset)
        orch.init_recbole_system()

        orch.train_eval()


    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")

    parser.add_argument(
        "--json_config",
        type=str,
        required=True,
        default="config.json",
        help="[str] Set for specific json config.",
    )

    args = parser.parse_args()

    _ = main(args)