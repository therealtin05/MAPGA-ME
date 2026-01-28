import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

import os
from src.utils.arguments import (
    load_config,
    parse_arguments,
    merge_configs,
    check_config,
)
from src.utils.logging import init_wandb
from src.visualization.visualize import plot_2d_map
from src.training.map_elites import (
    prepare_map_elites_multiagent_hanabi,
    prepare_map_elites_multiagent,
    prepare_map_elites,
    run_training,
    evaluate_adaptation,
    init_policy_network,
    init_controller_population_multiple_networks
)

import wandb

from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids, MultiAgentMapElitesRepertoire
from qdax import environments
from qdax.environments.multi_agent_wrappers import MultiAgentBraxWrapper

from qdax.utils.metrics import default_qd_metrics, CSVLogger

def main():
    args = parse_arguments()

    # Load the configuration file and merge it with the CLI arguments
    config = load_config(args.config)
    config = merge_configs(config, args)

    # Check the configuration
    check_config(config)

    # Initialise WandB
    init_wandb(config)

    config = wandb.config

    if config["disable_jit"]:
        jax.config.update("jax_disable_jit", True)

    # Init a random key
    random_key = jax.random.PRNGKey(config["seed"])

    # if config["multiagent"]:
    #     if config["env_name"] == "hanabi":
    #         preparation_fun = prepare_map_elites_multiagent_hanabi
    #     else:
    #         preparation_fun = prepare_map_elites_multiagent
    # else:
    #     preparation_fun = prepare_map_elites

    # # Init the MAP-Elites algorithm for multi agent
    # map_elites, repertoire, emitter_state, random_key = preparation_fun(
    #     random_key=random_key, **config
    # )

    # Create environment
    base_env_name = config.env_name.split("_")[0]
    env = environments.create(config.env_name, episode_length=config.episode_length)
    env = MultiAgentBraxWrapper(
        env,
        env_name=base_env_name,
        parameter_sharing=config.parameter_sharing,
        emitter_type=config.emitter_type,
        homogenisation_method=config.homogenisation_method,
    )
    num_agents = len(env.get_action_sizes())

    policy_networks = {
        agent_idx: init_policy_network(config.policy_hidden_layer_size, action_size)
        for agent_idx, action_size in env.get_action_sizes().items()
    }

    num_agents = len(policy_networks)
    random_key, subkey = jax.random.split(random_key)
    keys = jax.random.split(subkey, num=num_agents)

    fake_params = []
    reconstruction_fns = []
    for (agent_idx, agent_policy), agent_key in zip(
        policy_networks.items(), keys
    ):
        fake_batch = jnp.zeros(shape=(env.get_obs_sizes()[agent_idx],))
        fake_params = agent_policy.init(agent_key, fake_batch) # list of pytree each pytree represent batch of params for an i-th agent (n_agents = number of multiagent)
        _, rec_func = ravel_pytree(fake_params)
        reconstruction_fns.append(rec_func)



    repertoire_path = "/home/tin/Desktop/HaiDang/RL/Mix-ME/results/baseline/env_batch50/walker2d_uni/role_preserving/20260128_150548/"
    repertoire = MultiAgentMapElitesRepertoire.load(reconstruction_fn=reconstruction_fns, path=repertoire_path)

    # Plot the results
    plot_2d_map(
        repertoire=repertoire,
        **config,
    )

    # # Evaluate adaptation
    # if config.get("adaptation"):
    result = evaluate_adaptation(
        repertoire=repertoire,
        random_key=random_key,
        **config,
    )
    print(result)

if __name__ == "__main__":
    # Set the current working directory to the directory of this file
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
