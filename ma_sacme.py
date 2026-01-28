import os
import datetime

import functools
import time

import jax
import jax.numpy as jnp


from qdax.core.map_elites import MultiAgentMAPElites
from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids
from qdax import environments
from qdax.environments.multi_agent_wrappers import MultiAgentBraxWrapper
from qdax.tasks.brax_envs import scoring_function_brax_envs as scoring_function
from qdax.core.neuroevolution.buffers.buffer import QDTransition
from qdax.core.neuroevolution.networks.networks import MLP
from qdax.core.neuroevolution.networks.masac_networks import MultiagentPolicy
from qdax.core.emitters.mutation_operators import isoline_variation, polynomial_mutation
from qdax.utils.plotting import plot_map_elites_results

from qdax.core.emitters.ma_sac_me_emitter import MASACMEConfig, MASACMEEmitter
from qdax.utils.metrics import CSVLogger, default_qd_metrics

import argparse

# jax.config.update('jax_disable_jit', True)


parser = argparse.ArgumentParser("Now specify seed, env, and type of GA emitter")
parser.add_argument("--seed", help="random seed to specify", default=0, type=int)
parser.add_argument("--env", help="choose between walker2d_uni/hopper_uni/halfcheetah_uni/humanoid_uni/ant_uni", type=str)
parser.add_argument("--emitter_type", help="choose between naive/role_preserving", type=str)

args = parser.parse_args()


#@title QD Training Definitions Fields
#@markdown ---
env_name = args.env #@param['ant_uni', 'hopper_uni', 'walker_uni', 'halfcheetah_uni', 'humanoid_uni', 'ant_omni', 'humanoid_omni']
episode_length = 1000 #@param {type:"integer"}
num_iterations = 4000 #@param {type:"integer"}
seed = args.seed
policy_hidden_layer_sizes = (64, 64) #@param {type:"raw"}
emitter_type = args.emitter_type

proportion_to_mutate= 0.1
agents_to_mutate = 1
eta = 10.0
mut_val_bound = 0.5

homogenisation_method = "concat"
iso_sigma = 0.005 #@param {type:"number"}
line_sigma = 0.05 #@param {type:"number"}
num_init_cvt_samples = 50000 #@param {type:"integer"}
num_centroids = 1024 #@param {type:"integer"}
min_bd = 0. #@param {type:"number"}
max_bd = 1.0 #@param {type:"number"}

#@title PGA-ME Emitter Definitions Fields
proportion_mutation_ga = 0.5

# Options for safe mutation
proportion_to_mutate = 0.1
safe_mut_mag = 0.1
safe_mut_val_bound = 10_000.0
safe_mut_noise = False
safe_mutation_on_pg = False
pg_safe_mutation_percentage=0.5

# SAC params
env_batch_size = 50 #@param {type:"number"}
replay_buffer_size = 1000000 #@param {type:"number"}
critic_hidden_layer_size = (256, 256) #@param {type:"raw"}
critic_learning_rate = 3e-4 #@param {type:"number"}
greedy_learning_rate = 3e-4 #@param {type:"number"}
policy_learning_rate = 1e-3 #@param {type:"number"}
alpha_learing_rate = 3e-4
discount = 0.99 #@param {type:"number"}
reward_scaling = 1.0 #@param {type:"number"}
transitions_batch_size = 256 #@param {type:"number"}
soft_tau_update = 0.005 #@param {type:"number"}
num_critic_training_steps = 300 #@param {type:"number"}
num_pg_training_steps = 100 #@param {type:"number"}
fix_alpha = False
target_entropy_scale = 0.5
max_grad_norm=1000.0
policy_delay = 1 #@param {type:"number"}
independent_std = False # independent std from state
#@markdown ---


# Init environment
from src.training.map_elites import (
    init_controller_population_multiple_networks,
    init_multiple_policy_networks
)

# Create environment
base_env_name = env_name.split("_")[0]
env = environments.create(env_name, episode_length=episode_length)
env = MultiAgentBraxWrapper(
    env,
    env_name=base_env_name,
    parameter_sharing=False,
    emitter_type=emitter_type,
    homogenisation_method=homogenisation_method,
)
num_agents = len(env.get_action_sizes())
# Init a random key
random_key = jax.random.PRNGKey(seed)


# # Init population of controllers
random_key, subkey = jax.random.split(random_key)
keys = jax.random.split(subkey, num=env_batch_size)


# policy_network = {
#     agent_idx: MLP(
#         layer_sizes=policy_hidden_layer_sizes + (2 * action_size,),
#         # kernel_init=jax.nn.initializers.lecun_uniform(),
#         kernel_init=jax.nn.initializers.variance_scaling(1.0, "fan_in", "uniform"),
#     )
#     for agent_idx, action_size in env.get_action_sizes().items()
# }

policy_network = {
    agent_idx: MultiagentPolicy(
        hidden_layer_size=policy_hidden_layer_sizes,
        action_size=action_size,
        independent_std=independent_std,
    ) for agent_idx, action_size in env.get_action_sizes().items()
}


init_variables = init_controller_population_multiple_networks(
    env,
    policy_network,
    batch_size=env_batch_size,
    random_key=subkey
)

# Create the initial environment states
random_key, subkey = jax.random.split(random_key)
keys = jnp.repeat(jnp.expand_dims(subkey, axis=0), repeats=env_batch_size, axis=0)
reset_fn = jax.jit(jax.vmap(env.reset))
init_states = reset_fn(keys)

# Define the fonction to play a step with the policy in the environment
def play_step_fn(
  env_state,
  policy_params,
  random_key,
):
    """
    Play an environment step and return the updated state and the transition.
    """


    actions = {}
    random_key, subkey = jax.random.split(random_key)
    keys = jax.random.split(subkey, len(policy_params))

    for (agent_idx, network), params, obs_i in zip(
        policy_network.items(), policy_params, env.obs(env_state).values()
    ):
        dist_params = network.apply(params, obs_i)
        
        # The first half of parameters is for mean 
        action = jax.nn.tanh(dist_params[..., : dist_params.shape[-1] // 2])
        
        actions[agent_idx] = action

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

# Prepare the scoring function
bd_extraction_fn = environments.behavior_descriptor_extractor[env_name]
scoring_fn = functools.partial(
    scoring_function,
    init_states=init_states,
    episode_length=episode_length,
    play_step_fn=play_step_fn,
    behavior_descriptor_extractor=bd_extraction_fn,
)

# Get minimum reward value to make sure qd_score are positive
reward_offset = environments.reward_offset[env_name]

# Define a metrics function
metrics_function = functools.partial(
    default_qd_metrics,
    qd_offset=reward_offset * episode_length,
)


# Define the PG-emitter config
pga_emitter_config = MASACMEConfig(
    env_batch_size=env_batch_size,
    batch_size=transitions_batch_size,
    proportion_mutation_ga=proportion_mutation_ga,

    emitter_type=emitter_type,
    agents_to_mutate=agents_to_mutate,

    safe_mutation_on_pg=safe_mutation_on_pg,

    safe_mut_mag=safe_mut_mag,
    safe_mut_val_bound=safe_mut_val_bound,
    safe_mut_noise=safe_mut_noise,
    pg_safe_mutation_percentage=pg_safe_mutation_percentage,

    critic_hidden_layer_size=critic_hidden_layer_size,
    critic_learning_rate=critic_learning_rate,
    greedy_learning_rate=greedy_learning_rate,
    policy_learning_rate=policy_learning_rate,
    alpha_learning_rate=alpha_learing_rate,
    discount=discount,
    reward_scaling=reward_scaling,
    replay_buffer_size=replay_buffer_size,
    soft_tau_update=soft_tau_update,
    num_critic_training_steps=num_critic_training_steps,
    num_pg_training_steps=num_pg_training_steps,
    fix_alpha=fix_alpha,
    target_entropy_scale=target_entropy_scale,
    max_grad_norm=max_grad_norm,
    policy_delay=policy_delay,
)

# Get the emitter
variation_fn = functools.partial(
    isoline_variation, iso_sigma=iso_sigma, line_sigma=line_sigma
)
mutation_function = functools.partial(
    polynomial_mutation,
    eta=eta,
    minval=-mut_val_bound,
    maxval=mut_val_bound,
    proportion_to_mutate=proportion_to_mutate,
)
pg_emitter = MASACMEEmitter(
    config=pga_emitter_config,
    policy_network=policy_network,
    env=env,
    mutation_fn=mutation_function,
    variation_fn=variation_fn,
)
# Instantiate MAP Elites
map_elites = MultiAgentMAPElites(
    scoring_function=scoring_fn,
    emitter=pg_emitter,
    metrics_function=metrics_function,
)

# Compute the centroids
centroids, random_key = compute_cvt_centroids(
    num_descriptors=env.behavior_descriptor_length,
    num_init_cvt_samples=num_init_cvt_samples,
    num_centroids=num_centroids,
    minval=min_bd,
    maxval=max_bd,
    random_key=random_key,
)

# compute initial repertoire
repertoire, emitter_state, random_key = map_elites.init(
    init_variables, centroids, random_key
)

log_period = 1
num_loops = int(num_iterations / log_period)


timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

log_dir = f"results/SACME/env_batch{env_batch_size}/{env_name}/{timestamp}"
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

csv_logger = CSVLogger(
    f"{log_dir}/{env_name}-{emitter_type}-{'pg_safemut'+str(pg_safe_mutation_percentage) if safe_mutation_on_pg else ''}-s{seed}-{'dep_std' if not independent_std else ''}-{timestamp}-sacme-logs.csv",
    header=["loop", "iteration", "qd_score", "max_fitness", "coverage", "time", \
             'succ_mut', 'imp_mut', 'imp_var', 'imp_cross', 'succ_cross', 'succ_var']
)
all_metrics = {}

# main loop
map_elites_scan_update = map_elites.scan_update
for i in range(num_loops):
    start_time = time.time()
    # main iterations
    (repertoire, emitter_state, random_key,), metrics = jax.lax.scan(
        map_elites_scan_update,
        (repertoire, emitter_state, random_key),
        (),
        length=log_period,
    )
    timelapse = time.time() - start_time

    # log metrics
    logged_metrics = {"time": timelapse, "loop": 1+i, "iteration": 1 + i*log_period}
    for key, value in metrics.items():
        # take last value
        logged_metrics[key] = value[-1]

        # take all values
        if key in all_metrics.keys():
            all_metrics[key] = jnp.concatenate([all_metrics[key], value])
        else:
            all_metrics[key] = value

    repertoire.save(path=log_dir+"/")

    csv_logger.log(logged_metrics)