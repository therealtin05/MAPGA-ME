# ma_pgame.py
import os
import functools
import time
from typing import Dict, Any

import jax
import jax.numpy as jnp
import hydra
from omegaconf import DictConfig, OmegaConf

from qdax.core.map_elites import MAPElites
from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids
from qdax import environments
from qdax.environments.multi_agent_wrappers import MultiAgentBraxWrapper
from qdax.tasks.brax_envs import scoring_function_brax_envs as scoring_function
from qdax.core.neuroevolution.buffers.buffer import QDTransition
from qdax.core.neuroevolution.networks.networks import MLP
from qdax.core.emitters.mutation_operators import isoline_variation, polynomial_mutation
from qdax.utils.plotting import plot_map_elites_results

from qdax.core.emitters.ma_pga_me_emitter import MAPGAMEConfig, MAPGAMEEmitter
from qdax.utils.metrics import CSVLogger, default_qd_metrics

from src.training.map_elites import (
    init_controller_population_multiple_networks,
    init_multiple_policy_networks
)


def setup_environment(cfg: DictConfig):
    """Setup the multi-agent environment."""
    base_env_name = cfg.env.name.split("_")[0]
    env = environments.create(cfg.env.name, episode_length=cfg.env.episode_length)
    env = MultiAgentBraxWrapper(
        env,
        env_name=base_env_name,
        parameter_sharing=False,
        emitter_type=cfg.emitter.type,
        homogenisation_method=cfg.env.homogenisation_method,
    )
    return env


def setup_policy_networks(cfg: DictConfig, env):
    """Setup policy networks for each agent."""
    policy_network = {
        agent_idx: MLP(
            layer_sizes=cfg.env.policy_hidden_layer_sizes + [action_size],
            kernel_init=jax.nn.initializers.lecun_uniform(),
            final_activation=jnp.tanh,
        )
        for agent_idx, action_size in env.get_action_sizes().items()
    }
    return policy_network


def setup_play_step_fn(env, policy_network):
    """Setup the play step function."""
    def play_step_fn(env_state, policy_params, random_key):
        """Play an environment step and return the updated state and the transition."""
        actions = {
            agent_idx: network.apply(params, agent_obs)
            for (agent_idx, network), params, agent_obs in zip(
                policy_network.items(), policy_params, env.obs(env_state).values()
            )
        }

        state_desc = env_state.info["state_descriptor"]
        next_state = env.step(env_state, actions)
        flatten_action = jnp.concatenate([a for a in actions.values()])

        transition = QDTransition(
            obs=env_state.obs,
            next_obs=next_state.obs,
            rewards=next_state.reward,
            dones=next_state.done,
            actions=flatten_action,
            truncations=next_state.info["truncation"],
            state_desc=state_desc,
            next_state_desc=next_state.info["state_descriptor"],
        )

        return next_state, policy_params, random_key, transition
    
    return play_step_fn


def setup_emitter(cfg: DictConfig, env, policy_network):
    """Setup the PGA-ME emitter with support for different emitter types."""
    
    # Define the PG-emitter config
    pga_emitter_config = MAPGAMEConfig(
        env_batch_size=cfg.emitter.env_batch_size,
        batch_size=cfg.emitter.transitions_batch_size,
        proportion_mutation_ga=cfg.emitter.proportion_mutation_ga,
        emitter_type=cfg.emitter.type,
        variation_percentage=cfg.emitter.variation_percentage,
        crossplay_percentage=cfg.emitter.crossplay_percentage,
        agents_to_mutate=cfg.emitter.agents_to_mutate,
        critic_hidden_layer_size=cfg.emitter.critic_hidden_layer_size,
        critic_learning_rate=cfg.emitter.critic_learning_rate,
        greedy_learning_rate=cfg.emitter.greedy_learning_rate,
        policy_learning_rate=cfg.emitter.policy_learning_rate,
        noise_clip=cfg.emitter.noise_clip,
        policy_noise=cfg.emitter.policy_noise,
        discount=cfg.emitter.discount,
        reward_scaling=cfg.emitter.reward_scaling,
        replay_buffer_size=cfg.emitter.replay_buffer_size,
        soft_tau_update=cfg.emitter.soft_tau_update,
        num_critic_training_steps=cfg.emitter.num_critic_training_steps,
        num_pg_training_steps=cfg.emitter.num_pg_training_steps,
        policy_delay=cfg.emitter.policy_delay,
    )

    # Get the functions
    variation_fn = functools.partial(
        isoline_variation, 
        iso_sigma=cfg.emitter.iso_sigma, 
        line_sigma=cfg.emitter.line_sigma
    )
    
    mutation_function = functools.partial(
        polynomial_mutation,
        eta=cfg.emitter.eta,
        minval=-cfg.emitter.mut_val_bound,
        maxval=cfg.emitter.mut_val_bound,
        proportion_to_mutate=cfg.emitter.proportion_to_mutate,
    )

    pg_emitter = MAPGAMEEmitter(
        config=pga_emitter_config,
        policy_network=policy_network,
        env=env,
        mutation_fn=mutation_function,
        variation_fn=variation_fn,
    )
    
    return pg_emitter


def setup_logging(cfg: DictConfig):
    """Setup logging directory and CSV logger."""
    import datetime
    
    log_dir = f"{cfg.log_dir}/env_batch{cfg.emitter.env_batch_size}/{cfg.env.name}/{cfg.emitter.type}"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # Add timestamp to filename
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = (
        f"ga{cfg.emitter.proportion_mutation_ga}-"
        f"v{cfg.emitter.variation_percentage}-"
        f"c{cfg.emitter.crossplay_percentage}-"
        f"{cfg.env.name}-{cfg.emitter.type}_pgame-s{cfg.seed}-{timestamp}-logs.csv"
    )
    
    csv_logger = CSVLogger(
        f"{log_dir}/{filename}",
        header=["loop", "iteration", "qd_score", "max_fitness", "coverage", "time", 
                'succ_mut', 'imp_mut', 'imp_var', 'imp_cross', 'succ_cross', 'succ_var']
    )
    
    return csv_logger


@hydra.main(version_base=None, config_path="config", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training function."""
    print("Configuration:")
    print(OmegaConf.to_yaml(cfg))
    
    # Initialize random key
    random_key = jax.random.PRNGKey(cfg.seed)
    
    # Setup environment
    env = setup_environment(cfg)
    num_agents = len(env.get_action_sizes())
    print(f"Environment: {cfg.env.name}, Agents: {num_agents}, Emitter: {cfg.emitter.type}")
    
    # Setup policy networks
    policy_network = setup_policy_networks(cfg, env)
    
    # Initialize population
    random_key, subkey = jax.random.split(random_key)
    init_variables = init_controller_population_multiple_networks(
        env, policy_network, batch_size=cfg.emitter.env_batch_size, random_key=subkey
    )
    
    # Create initial environment states
    random_key, subkey = jax.random.split(random_key)
    keys = jnp.repeat(jnp.expand_dims(subkey, axis=0), repeats=cfg.emitter.env_batch_size, axis=0)
    reset_fn = jax.jit(jax.vmap(env.reset))
    init_states = reset_fn(keys)
    
    # Setup play step function
    play_step_fn = setup_play_step_fn(env, policy_network)
    
    # Prepare scoring function
    bd_extraction_fn = environments.behavior_descriptor_extractor[cfg.env.name]
    scoring_fn = functools.partial(
        scoring_function,
        init_states=init_states,
        episode_length=cfg.env.episode_length,
        play_step_fn=play_step_fn,
        behavior_descriptor_extractor=bd_extraction_fn,
    )
    
    # Setup metrics
    reward_offset = environments.reward_offset[cfg.env.name]
    metrics_function = functools.partial(
        default_qd_metrics,
        qd_offset=reward_offset * cfg.env.episode_length,
    )
    
    # Setup emitter
    pg_emitter = setup_emitter(cfg, env, policy_network)
    
    # Instantiate MAP-Elites
    map_elites = MAPElites(
        scoring_function=scoring_fn,
        emitter=pg_emitter,
        metrics_function=metrics_function,
    )
    
    # Compute centroids
    centroids, random_key = compute_cvt_centroids(
        num_descriptors=env.behavior_descriptor_length,
        num_init_cvt_samples=cfg.env.num_init_cvt_samples,
        num_centroids=cfg.env.num_centroids,
        minval=cfg.env.min_bd,
        maxval=cfg.env.max_bd,
        random_key=random_key,
    )
    
    # Initialize repertoire
    repertoire, emitter_state, random_key = map_elites.init(
        init_variables, centroids, random_key
    )
    
    # Setup logging
    csv_logger = setup_logging(cfg)
    
    # Training loop
    num_loops = int(cfg.training.num_iterations / cfg.log_period)
    all_metrics = {}
    
    map_elites_scan_update = map_elites.scan_update
    
    print(f"Starting training for {cfg.training.num_iterations} iterations...")
    print(f"Emitter type: {cfg.emitter.type}, Agents to mutate: {cfg.emitter.agents_to_mutate}")
    
    for i in range(num_loops):
        start_time = time.time()
        
        # Main iterations
        (repertoire, emitter_state, random_key,), metrics = jax.lax.scan(
            map_elites_scan_update,
            (repertoire, emitter_state, random_key),
            (),
            length=cfg.log_period,
        )
        
        timelapse = time.time() - start_time
        
        # Log metrics
        logged_metrics = {"time": timelapse, "loop": 1+i, "iteration": 1 + i*cfg.log_period}
        for key, value in metrics.items():
            logged_metrics[key] = value[-1]
            
            if key in all_metrics.keys():
                all_metrics[key] = jnp.concatenate([all_metrics[key], value])
            else:
                all_metrics[key] = value
        
        csv_logger.log(logged_metrics)
        

if __name__ == "__main__":
    main()