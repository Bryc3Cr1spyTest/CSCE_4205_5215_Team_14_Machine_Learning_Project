from sklearn.ensemble import RandomForestClassifier
from evaluation.evaluator import (
    Evaluator,
    fit_predict_timing,
    save_results,
    save_participant_results,
    save_confusion_matrices,
    save_hardware_info
)

SEED = 14

evaluator = Evaluator('eng')

# Hyperparameters to tune - max_features, min_samples_leaf, max_depth, 
# max_samples (controls amount of samples a single estimator considers during trn),
# criterion, class_weight (test balanced), n_jobs (for multithreading)

base_rand_forests = dict(n_estimators=100, max_features='sqrt', min_samples_leaf=1,
                        max_depth=None, max_samples=None, class_weight=None, 
                        criterion='gini', bootstrap=True, n_jobs=-1, random_state=SEED)

# List of tuning hyperparameters
hyperparameters = [
    ('max_features', ['sqrt', 'log2', 0.1, 0.2]),
    ('min_samples_leaf', [1,2,5]),
    ('max_depth', [None, 20, 10]),
    ('max_samples', [None, 0.7, 0.5]),
    ('class_weight', [None, 'balanced']),
    ('criterion', ['gini', 'entropy'])
]

# Function to test different hyperparameter configurations' performance
# Returns a mean f1_score value for a particular set of hyperparameters passed
# saves rows and participant_rows
def test_hyperparams(params):
    def model_fn(X_train, y_train, X_eval):
        return fit_predict_timing(lambda: RandomForestClassifier(**params), 
                                  X_train, y_train, X_eval)
    result = evaluator.evaluate_cv(model_fn, 'rand_forest_tuning')
    for row in result['rows']:
        row.update({key: str(value) for key, value in params.items()})
    save_results(result, 'results/random_forests', 'random_forest_tuning_cv.csv', seed = SEED)
    save_participant_results(result, 'results/random_forests', 'random_forest_cv_participants.csv')
    f1_scores = [res['macro_f1'] for res in result['rows']]
    return sum(f1_scores) / len(f1_scores)

# Determines optimal parameters by tuning one parameter at a time
optimal_model = dict(base_rand_forests)
model_config_cache = {}
for name, values in hyperparameters:
    scores = {}
    for value in values:
        params = {**optimal_model, name: value}
        key = tuple(sorted((k, str(x)) for k, x in params.items()))
        if key not in model_config_cache:
            model_config_cache[key] = test_hyperparams(params)
        scores[value] = model_config_cache[key]
        print(f'{name}={value}: mean macro-F1 percentage {scores[value] * 100:.2f}%')
    optimal_model[name] = max(scores, key=scores.get)
    print(f'Current optimal parameter: {name}={optimal_model[name]}\n')
print(f'Optimal model configuration: {optimal_model}')

# The optimal model configuration parameters
optimal_model_config = {'n_estimators': 100, 'max_features': 'log2', 'min_samples_leaf': 2, 'max_depth': 20, 
                        'max_samples': None, 'class_weight': None, 'criterion': 'entropy', 'bootstrap': True, 
                        'n_jobs': -1, 'random_state': SEED}

# Saves hardware info
save_hardware_info('results/random_forests', 'hardware_info.json')

# Final model function based on optimal hyperparameters
def model_fn(X_train, y_train, X_eval):
    return fit_predict_timing(lambda: RandomForestClassifier(**optimal_model_config), X_train, y_train, X_eval)

# Stores and saves the results rows, participant_rows, and test confusion matrix
result = evaluator.evaluate_test(model_fn, 'random_forest')
save_results(result, 'results/random_forests', 'random_forest_test.csv', seed=SEED)
save_participant_results(result, 'results/random_forests', 'random_forest_test_participants.csv')
save_confusion_matrices(result, 'results/random_forests', 'random_forest_test_cm.npz')