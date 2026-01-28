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
from qdax.core.emitters.mutation_operators import isoline_variation, polynomial_mutation
from qdax.utils.plotting import plot_map_elites_results

from qdax.core.emitters.ma_pga_me_emitter import MAPGAMEConfig, MAPGAMEEmitter
from qdax.utils.metrics import CSVLogger, default_qd_metrics


import argparse

parser = argparse.ArgumentParser("Now specify seed, env, and type of GA emitter")
parser.add_argument("--seed", help="random seed to specify", default=0, type=int)
parser.add_argument("--env", help="choose between walker2d_uni/hopper_uni/halfcheetah_uni/humanoid_uni/ant_uni", type=str)
parser.add_argument("--emitter_type", help="choose between naive/role_preserving", type=str)

args = parser.parse_args()


jax.config.update('jax_log_compiles', False)

#@title QD Training Definitions Fields
#@markdown ---
env_name = args.env #@param['ant_uni', 'hopper_uni', 'walker_uni', 'halfcheetah_uni', 'humanoid_uni', 'ant_omni', 'humanoid_omni']
episode_length = 1000 #@param {type:"integer"}
num_iterations = 4000 #@param {type:"integer"}
seed = args.seed
policy_hidden_layer_sizes = (64, 64) #@param {type:"raw"}
emitter_type = args.emitter_type



homogenisation_method = "concat"
iso_sigma = 0.005 #@param {type:"number"}
line_sigma = 0.05 #@param {type:"number"}
num_init_cvt_samples = 50000 #@param {type:"integer"}
num_centroids = 1024 #@param {type:"integer"}
min_bd = 0. #@param {type:"number"}
max_bd = 1.0 #@param {type:"number"}

#@title PGA-ME Emitter Definitions Fields
proportion_mutation_ga = 0.5

variation_percentage = 0.7
crossplay_percentage = 0.3
safe_mutation_percentage = 0.0


# Options of normal mutation 
agents_to_mutate = 1
eta = 10.0
mut_val_bound = 0.5

# Options for safe mutation
proportion_to_mutate = 0.1
safe_mut_mag = 0.1
safe_mut_val_bound = 10_000.0
safe_mut_noise = False
safe_mutation_on_crossplay = False
safe_mutation_on_pg = False
pg_safe_mutation_percentage=1.0

# TD3 params
env_batch_size = 100 #@param {type:"number"}
num_warmstart_steps: int = 25_600
replay_buffer_size = 1_000_000 #@param {type:"number"}
critic_hidden_layer_size = (256, 256) #@param {type:"raw"}
critic_learning_rate = 3e-4 #@param {type:"number"}
greedy_learning_rate = 3e-4 #@param {type:"number"}
policy_learning_rate = 1e-3 #@param {type:"number"}
noise_clip = 0.5 #@param {type:"number"}
policy_noise = 0.2 #@param {type:"number"}
discount = 0.99 #@param {type:"number"}
reward_scaling = 1.0 #@param {type:"number"}
transitions_batch_size = 256 #@param {type:"number"}
soft_tau_update = 0.005 #@param {type:"number"}
num_critic_training_steps = 3000 #@param {type:"number"}
num_pg_training_steps = 100 #@param {type:"number"}
policy_delay = 2 #@param {type:"number"}
max_grad_norm = 100.0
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

# # Init policy network
# policy_layer_sizes = policy_hidden_layer_sizes + (env.action_size,)
# policy_network = MLP(
#     layer_sizes=policy_layer_sizes,
#     kernel_init=jax.nn.initializers.lecun_uniform(),
#     final_activation=jnp.tanh,
# )

# # Init population of controllers
random_key, subkey = jax.random.split(random_key)
keys = jax.random.split(subkey, num=env_batch_size)
# fake_batch = jnp.zeros(shape=(env_batch_size, env.observation_size))
# init_variables = jax.vmap(policy_network.init)(keys, fake_batch)

policy_network = {
    agent_idx: MLP(
        layer_sizes=policy_hidden_layer_sizes + (action_size,),
        kernel_init=jax.nn.initializers.lecun_uniform(),
        final_activation=jnp.tanh,
    )
    for agent_idx, action_size in env.get_action_sizes().items()
}

print("agent_action_size:",env.get_action_sizes())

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

    # actions = policy_network.apply(policy_params, env_state.obs)
    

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
pga_emitter_config = MAPGAMEConfig(
    env_batch_size=env_batch_size,
    num_warmstart_steps=num_warmstart_steps,
    batch_size=transitions_batch_size,
    proportion_mutation_ga=proportion_mutation_ga,

    variation_percentage=variation_percentage,
    crossplay_percentage=crossplay_percentage,
    safe_mutation_percentage=safe_mutation_percentage,

    safe_mutation_on_crossplay=safe_mutation_on_crossplay,
    safe_mutation_on_pg=safe_mutation_on_pg,

    safe_mut_mag=safe_mut_mag,
    safe_mut_val_bound=safe_mut_val_bound,
    safe_mut_noise=safe_mut_noise,
    pg_safe_mutation_percentage=pg_safe_mutation_percentage,

    emitter_type=emitter_type,
    agents_to_mutate=agents_to_mutate,

    critic_hidden_layer_size=critic_hidden_layer_size,
    critic_learning_rate=critic_learning_rate,
    greedy_learning_rate=greedy_learning_rate,
    policy_learning_rate=policy_learning_rate,
    noise_clip=noise_clip,
    policy_noise=policy_noise,
    discount=discount,
    reward_scaling=reward_scaling,
    replay_buffer_size=replay_buffer_size,
    soft_tau_update=soft_tau_update,
    num_critic_training_steps=num_critic_training_steps,
    num_pg_training_steps=num_pg_training_steps,
    policy_delay=policy_delay,
    max_grad_norm=max_grad_norm,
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
pg_emitter = MAPGAMEEmitter(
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

log_dir = f"results/TD3ME/env_batch{env_batch_size}/{env_name}/{timestamp}"
if not os.path.exists(log_dir):
    os.makedirs(log_dir)


csv_logger = CSVLogger(
    f"{log_dir}/ga{proportion_mutation_ga}-v{variation_percentage}-c{crossplay_percentage}-s{safe_mutation_percentage}-{'safe_mut_on_crossplay' if safe_mutation_on_crossplay else ''}-{env_name}-{emitter_type}_pgame-s{seed}-{timestamp}-logs.csv",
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