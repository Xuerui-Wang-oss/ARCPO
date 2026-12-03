import argparse
import math

"""
Here are the param for the training
"""

def get_args():
    parser = argparse.ArgumentParser()
    
    # the environment setting
    parser.add_argument('--env-name', type=str, default='FetchReach-v4', help='the environment name')
    
    parser.add_argument('--goal-type', type=str, default='auto', 
                        help='goal type: "full" for FetchEnv and HandManipulateEgg, "rotate" for HandManipulateBlock and HandManipulatePen')
    
    parser.add_argument('--n-epochs', type=int, default=200, help='the number of epochs to train the agent')
    parser.add_argument('--n-cycles', type=int, default=50, help='the times to collect samples per epoch')
    parser.add_argument('--n-batches', type=int, default=40, help='the times to update the network')
    parser.add_argument('--lambda-start', type=float, default=0.1,
                        help='initial quality coefficient in the adaptive replay distribution')
    parser.add_argument('--lambda-max', type=float, default=5.0,
                        help='upper bound on the adaptive quality coefficient')
    parser.add_argument('--lambda-target-epochs', type=int, default=150,
                        help='reference epochs for the base-rate lambda schedule to reach lambda-max')
    parser.add_argument('--lambda-eta-beta', type=float, default=0.7,
                        help='EMA smoothing coefficient for the epoch-level lambda growth rate')
    parser.add_argument('--save-interval', type=int, default=5, help='the interval that save the trajectory')
    parser.add_argument('--seed', type=int, default=5, help='random seed')
    parser.add_argument('--num-workers', type=int, default=1, help='the number of cpus to collect samples')
    parser.add_argument('--replay-strategy', type=str, default='future', help='the HER strategy')
    parser.add_argument('--save-dir', type=str, default='saved_models/', help='the path to save the models')
    parser.add_argument('--noise-eps', type=float, default=0.2, help='noise eps')
    parser.add_argument('--random-eps', type=float, default=0.3, help='random eps')
    parser.add_argument('--buffer-size', type=int, default=int(1e6), help='the size of the buffer')
    parser.add_argument('--replay-k', type=int, default=4, help='ratio to be replace')
    parser.add_argument('--clip-obs', type=float, default=200, help='the clip ratio')
    parser.add_argument('--batch-size', type=int, default=256, help='the sample batch size')
    # original is 0.98
    parser.add_argument('--gamma', type=float, default=0.98, help='the discount factor')
    # actor network
    parser.add_argument('--action-l2', type=float, default=0.1, help='l2 reg')
    parser.add_argument('--lr-actor', type=float, default=0.001, help='the learning rate of the actor')
    parser.add_argument('--lr-critic', type=float, default=0.001, help='the learning rate of the critic')
    parser.add_argument('--infonce-weight', type=float, default=1.0,
                        help='InfoNCE auxiliary-loss weight in the critic objective')
    parser.add_argument('--detach-td-trunk', action='store_true',
                        help='stop critic TD loss from updating the shared representation')
    parser.add_argument('--grad-cosine-interval', type=int, default=500,
                        help='critic updates between shared-gradient diagnostics; 0 disables')
    parser.add_argument('--polyak', type=float, default=0.95, help='soft-update coefficient for the TD value-head target networks')
    parser.add_argument('--n-test-rollouts', type=int, default=10, help='the number of tests')
    parser.add_argument('--clip-range', type=float, default=5, help='the clip range')
    parser.add_argument('--demo-length', type=int, default=20, help='the demo length')
    parser.add_argument('--cuda', action='store_true', help='if use gpu do the acceleration')
    parser.add_argument('--num-rollouts-per-mpi', type=int, default=2, help='the rollouts per mpi')

    args = parser.parse_args()

    if not math.isfinite(args.infonce_weight) or args.infonce_weight < 0:
        parser.error('--infonce-weight must be finite and non-negative')
    if args.detach_td_trunk and args.infonce_weight == 0:
        parser.error('--detach-td-trunk requires a positive --infonce-weight')
    if args.grad_cosine_interval < 0:
        parser.error('--grad-cosine-interval must be non-negative')
    if args.n_cycles <= 0:
        parser.error('--n-cycles must be positive')
    if not math.isfinite(args.lambda_start) or args.lambda_start <= 0:
        parser.error('--lambda-start must be finite and positive')
    if (not math.isfinite(args.lambda_max)
            or args.lambda_max < args.lambda_start):
        parser.error('--lambda-max must be finite and no smaller than --lambda-start')
    if args.lambda_target_epochs <= 0:
        parser.error('--lambda-target-epochs must be positive')
    if (not math.isfinite(args.lambda_eta_beta)
            or args.lambda_eta_beta < 0
            or args.lambda_eta_beta >= 1):
        parser.error('--lambda-eta-beta must be within [0, 1)')
    
    if args.goal_type == 'auto':
        if 'Fetch' in args.env_name:
            args.goal_type = 'full'
        elif 'HandManipulateEgg' in args.env_name:
            args.goal_type = 'full'
        elif 'HandManipulateBlock' in args.env_name:
            args.goal_type = 'rotate'
        elif 'HandManipulatePen' in args.env_name:
            args.goal_type = 'rotate'
        elif 'HandReach' in args.env_name:
            args.goal_type = 'full'
        else:
            # Default to 'full' if no specific goal type is found
            # Maze environments are all used th be 'full' goal type
            args.goal_type = 'full'

    return args
