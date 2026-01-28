# ma_simple.py
import os
import functools
import time
from typing import Dict, Any

import jax
import jax.numpy as jnp

from qdax.core.map_elites import MultiAgentMAPElites
from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids
from qdax import environments
from qdax.environments.multi_agent_wrappers import MultiAgentBraxWrapper
from qdax.tasks.brax_envs import scoring_function_brax_envs as scoring_function
from qdax.core.neuroevolution.buffers.buffer import QDTransition
from qdax.core.neuroevolution.networks.networks import MLP
from qdax.core.emitters.mutation_operators import isoline_variation, polynomial_mutation
from qdax.core.emitters.ma_standard_emitters import (
    NaiveMultiAgentMixingEmitter,
    MultiAgentEmitter,
)
from qdax.utils.metrics import CSVLogger, default_qd_metrics
import datetime
import argparse

# =============================================================================
# CONFIGURATION - MODIFY THESE VALUES AS NEEDED
# =============================================================================

parser = argparse.ArgumentParser("Now specify seed, env, and type of GA emitter")
parser.add_argument("--seed", help="random seed to specify", default=0, type=int)
parser.add_argument("--env", help="choose between walker2d_uni/hopper_uni/halfcheetah_uni/humanoid_uni/ant_uni", type=str)
parser.add_argument("--emitter_type", help="choose between naive/role_preserving", type=str)

args = parser.parse_args()


CONFIG = {
    # Debug
    "disable_jit": False,
    "seed": args.seed,
    
    # Logging
    "log_period": 1,
    
    # Environment
    "env_name": args.env,  # walker2d_uni, ant_uni, hopper_uni, humanoid_uni
    "episode_length": 1000,
    
    # Training
    "batch_size": 50,
    "num_iterations": 4000,
    
    # Policy Network
    "policy_hidden_layer_sizes": [64, 64],
    "parameter_sharing": False,
    
    # MAP-Elites
    "iso_sigma": 0.005,
    "line_sigma": 0.05,
    "num_init_cvt_samples": 50000,
    "num_centroids": 1024,
    "min_bd": 0.0,
    "max_bd": 1.0,
    
    # Emitter
    "emitter_type": args.emitter_type,  # "naive" or "role_preserving"
    "homogenisation_method": "concat",
    "k_mutations": 1,  # number of agents to mutate
    
    # Mutation parameters
    "eta": 10.0,
    "mut_val_bound": 0.5,
    "proportion_to_mutate": 0.1,
    "variation_percentage": 0.3 if args.emitter_type == 'role_preserving' else 0.5,
    "crossplay_percentage": 0.3,
}

# =============================================================================
# FUNCTIONS
# =============================================================================

def init_multiple_policy_networks(env, policy_hidden_layer_sizes):
    """Initialize policy networks for each agent."""
    action_sizes = env.get_action_sizes()
    policy_networks = {
        agent_idx: MLP(
            layer_sizes=policy_hidden_layer_sizes + [action_size],
            kernel_init=jax.nn.initializers.lecun_uniform(),
            final_activation=jnp.tanh,
        )
        for agent_idx, action_size in action_sizes.items()
    }
    return policy_networks


def init_controller_population_multiple_networks(env, policy_networks, batch_size, random_key):
    """Initialize population of controllers for multiple networks."""
    num_agents = len(policy_networks)
    random_key, subkey = jax.random.split(random_key)
    keys = jax.random.split(subkey, num=num_agents * batch_size)

    init_variables = []
    for (agent_idx, agent_policy), agent_keys in zip(
        policy_networks.items(), jnp.split(keys, num_agents, axis=0)
    ):
        fake_batch = jnp.zeros(shape=(batch_size, env.get_obs_sizes()[agent_idx]))
        init_variables.append(jax.vmap(agent_policy.init)(agent_keys, fake_batch))

    return init_variables


def make_play_step_fn(env, policy_networks):
    """Create the play step function."""
    def play_step_fn(env_state, policy_params, random_key):
        """Play an environment step and return the updated state and the transition."""
        obs = env.obs(env_state)
        actions = {
            agent_idx: network.apply(params, agent_obs)
            for (agent_idx, network), params, agent_obs in zip(
                policy_networks.items(), policy_params, obs.values()
            )
        }

        state_desc = env_state.info["state_descriptor"]
        next_state = env.step(env_state, actions)

        transition = QDTransition(
            obs=env_state.obs,
            next_obs=next_state.obs,
            rewards=next_state.reward,
            dones=next_state.done,
            actions=actions,
            truncations=next_state.info["truncation"],
            state_desc=state_desc,
            next_state_desc=next_state.info["state_descriptor"],
        )

        return next_state, policy_params, random_key, transition
    
    return play_step_fn


def setup_environment(config):
    """Setup the multi-agent Brax environment."""
    env_name = config["env_name"]
    base_env_name = env_name.split("_")[0]
    
    env = environments.create(env_name, episode_length=config["episode_length"])
    env = MultiAgentBraxWrapper(
        env,
        env_name=base_env_name,
        parameter_sharing=config["parameter_sharing"],
        emitter_type=config["emitter_type"],
        homogenisation_method=config["homogenisation_method"],
    )
    return env


def setup_emitter(config, env, policy_networks, num_agents):
    """Setup the emitter based on configuration."""
    # Define mutation and variation functions
    variation_fn = functools.partial(
        isoline_variation, 
        iso_sigma=config["iso_sigma"], 
        line_sigma=config["line_sigma"]
    )
    
    mutation_function = functools.partial(
        polynomial_mutation,
        eta=config["eta"],
        minval=-config["mut_val_bound"],
        maxval=config["mut_val_bound"],
        proportion_to_mutate=config["proportion_to_mutate"],
    )

    # Create emitter based on type
    if config["emitter_type"] == "naive":
        emitter = NaiveMultiAgentMixingEmitter(
            mutation_fn=mutation_function,
            variation_fn=variation_fn,
            variation_percentage=config["variation_percentage"],
            batch_size=config["batch_size"],
            num_agents=num_agents,
            agents_to_mutate=config["k_mutations"],
        )
    else:  # role_preserving
        emitter = MultiAgentEmitter(
            mutation_fn=mutation_function,
            variation_fn=variation_fn,
            variation_percentage=config["variation_percentage"],
            crossplay_percentage=config["crossplay_percentage"],
            batch_size=config["batch_size"],
            num_agents=num_agents,
            role_preserving=config["emitter_type"] == "role_preserving",
            agents_to_mutate=config["k_mutations"],
        )
    
    return emitter


# def setup_logging(config):
#     """Setup CSV logging."""
#     import datetime
    
#     # Create log directory
#     log_dir = f"results/baseline/env_batch{config['batch_size']}/{config['emitter_type']}"
#     if not os.path.exists(log_dir):
#         os.makedirs(log_dir)
    
#     # Add timestamp to filename
#     timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
#     filename = f"{config['env_name']}-{config['emitter_type']}-s{config['seed']}-{timestamp}-logs.csv"
    
#     csv_logger = CSVLogger(
#         f"{log_dir}/{filename}",
#         header=["loop", "iteration", "qd_score", "max_fitness", "coverage", "time", 
#                 'succ_mut', 'imp_mut', 'imp_var', 'imp_cross', 'succ_cross', 'succ_var']
#     )
    
#     return csv_logger


def main():
    """Main training function."""
    # Set working directory to script location
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    # Use global config
    config = CONFIG
    
    print("Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()
    
    # Set JAX config
    if config["disable_jit"]:
        jax.config.update("jax_disable_jit", True)
    
    # Initialize random key
    random_key = jax.random.PRNGKey(config["seed"])
    
    # Setup environment
    env = setup_environment(config)
    num_agents = len(env.get_action_sizes())
    print(f"Environment: {config['env_name']}, Agents: {num_agents}, Emitter: {config['emitter_type']}")
    
    # Setup policy networks
    policy_networks = init_multiple_policy_networks(env, config["policy_hidden_layer_sizes"])
    
    # Initialize population
    random_key, subkey = jax.random.split(random_key)
    init_variables = init_controller_population_multiple_networks(
        env, policy_networks, config["batch_size"], subkey
    )
    
    # Create initial environment states
    random_key, subkey = jax.random.split(random_key)
    keys = jnp.repeat(jnp.expand_dims(subkey, axis=0), repeats=config["batch_size"], axis=0)
    reset_fn = jax.jit(jax.vmap(env.reset))
    init_states = reset_fn(keys)
    
    # Setup play step function
    play_step_fn = make_play_step_fn(env, policy_networks)
    
    # Prepare scoring function
    bd_extraction_fn = environments.behavior_descriptor_extractor[config["env_name"]]
    scoring_fn = functools.partial(
        scoring_function,
        init_states=init_states,
        episode_length=config["episode_length"],
        play_step_fn=play_step_fn,
        behavior_descriptor_extractor=bd_extraction_fn,
    )
    
    # Setup metrics
    reward_offset = environments.reward_offset[config["env_name"]]
    metrics_function = functools.partial(
        default_qd_metrics,
        qd_offset=reward_offset * config["episode_length"],
    )
    
    # Setup emitter
    emitter = setup_emitter(config, env, policy_networks, num_agents)
    
    # Instantiate MAP-Elites
    map_elites = MultiAgentMAPElites(
        scoring_function=scoring_fn,
        emitter=emitter,
        metrics_function=metrics_function,
    )
    
    # Compute centroids
    centroids, random_key = compute_cvt_centroids(
        num_descriptors=env.behavior_descriptor_length,
        num_init_cvt_samples=config["num_init_cvt_samples"],
        num_centroids=config["num_centroids"],
        minval=config["min_bd"],
        maxval=config["max_bd"],
        random_key=random_key,
    )
    
    # Initialize repertoire
    repertoire, emitter_state, random_key = map_elites.init(
        init_variables, centroids, random_key
    )
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # Create log directory
    log_dir = f"results/baseline/env_batch{config['batch_size']}/{config['env_name']}/{config['emitter_type']}/{timestamp}"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    

    filename = f"{config['env_name']}-{config['emitter_type']}-s{config['seed']}-{timestamp}-logs.csv"
    
    csv_logger = CSVLogger(
        f"{log_dir}/{filename}",
        header=["loop", "iteration", "qd_score", "max_fitness", "coverage", "time", 
                'succ_mut', 'imp_mut', 'imp_var', 'imp_cross', 'succ_cross', 'succ_var']
    )

    # Training loop
    num_loops = int(config["num_iterations"] / config["log_period"])
    all_metrics = {}
    
    map_elites_scan_update = map_elites.scan_update
    
    print(f"Starting training for {config['num_iterations']} iterations...")
    
    for i in range(num_loops):
        start_time = time.time()
        
        # Main iterations
        (repertoire, emitter_state, random_key,), metrics = jax.lax.scan(
            map_elites_scan_update,
            (repertoire, emitter_state, random_key),
            (),
            length=config["log_period"],
        )
        
        timelapse = time.time() - start_time
        
        # Log metrics
        logged_metrics = {"time": timelapse, "loop": 1+i, "iteration": 1 + i*config["log_period"]}
        for key, value in metrics.items():
            logged_metrics[key] = value[-1]
            
            if key in all_metrics.keys():
                all_metrics[key] = jnp.concatenate([all_metrics[key], value])
            else:
                all_metrics[key] = value
        
        csv_logger.log(logged_metrics)
        
        # Print progress
        if (i + 1) % 10 == 0:
            print(f"Loop {i+1}/{num_loops}, QD Score: {logged_metrics['qd_score']:.2f}, "
                  f"Coverage: {logged_metrics['coverage']:.3f}")
    
        repertoire.save(path=log_dir+"/")


if __name__ == "__main__":
    main()