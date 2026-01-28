# python ma_pgame.py 
# python hydra_ma_pgame.py --multirun env=walker2d_uni emitter=role_preserving seed=4,5 emitter.proportion_mutation_ga=0.5

# python main.py --env_name=walker2d_uni --seed=1 --emitter_type=naive
# python main.py --env_name=walker2d_uni --seed=2 --emitter_type=naive
#
# python main.py --env_name=walker2d_uni --seed=3 --emitter_type=role_preserving
# python main.py --env_name=walker2d_uni --seed=4 --emitter_type=role_preserving

# python main.py --env_name=hopper_uni --seed=1 --emitter_type=naive
# python main.py --env_name=hopper_uni --seed=2 --emitter_type=naive

# python main.py --env_name=hopper_uni --seed=1 --emitter_type=role_preserving
# python main.py --env_name=hopper_uni --seed=2 --emitter_type=role_preserving


python eval_repertoire.py --env_name=walker2d_uni --seed=3 --emitter_type=role_preserving