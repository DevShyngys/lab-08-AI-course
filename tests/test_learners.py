"""My three Lab 07 functions against the checks supplied in lab08_core."""

from lab08_core import check_bellman_backup, check_q_learning
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_passes_supplied_check():
    check_bellman_backup(bellman_backup)


def test_q_learning_functions_pass_supplied_check():
    check_q_learning(epsilon_greedy, q_update)
