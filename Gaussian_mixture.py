import numpy as np
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
import os

def run_simulation(n_train=10000, n_test=5000, epsilon=1.5, noise_stds=np.linspace(0, 3.0, 15), n_trials=5, dims=[2, 10, 50]):
    # Dictionaries to hold results
    results = {}
    
    for d in dims:
        print(f"Simulating for Dimension: {d}...")
        results[d] = {
            'LDA': {'clean': np.zeros((n_trials, len(noise_stds))),
                    'adv_l2': np.zeros((n_trials, len(noise_stds))),
                    'adv_linf': np.zeros((n_trials, len(noise_stds))),
                    'adv_rand': np.zeros((n_trials, len(noise_stds)))},
            'MLP': {'clean': np.zeros((n_trials, len(noise_stds))),
                    'adv_l2': np.zeros((n_trials, len(noise_stds))),
                    'adv_linf': np.zeros((n_trials, len(noise_stds))),
                    'adv_rand': np.zeros((n_trials, len(noise_stds)))}
        }
        
        # We scale the mean vector by 1/sqrt(d) so that the Euclidean distance 
        # between cluster centers remains perfectly constant regardless of dimensions.
        v = 1.0 / np.sqrt(d)
        mu0 = np.full(d, -v)
        mu1 = np.full(d, v)
        cov = np.eye(d) * 0.5
        
        for trial in range(n_trials):
            # 2. Generate Train Data
            class0_train = np.random.multivariate_normal(mu0, cov, n_train)
            class1_train = np.random.multivariate_normal(mu1, cov, n_train)
            X_train = np.vstack([class0_train, class1_train])
            y_train = np.array([0]*n_train + [1]*n_train)
            
            # Fit Classifiers
            lda = LinearDiscriminantAnalysis().fit(X_train, y_train)
            mlp = MLPClassifier(hidden_layer_sizes=(10, 10), max_iter=1000, random_state=42).fit(X_train, y_train)
            
            # Extract gradient direction from LDA
            w = lda.coef_[0]
            w_norm = w / np.linalg.norm(w)
            
            # 3. Generate Test Data
            class0_test = np.random.multivariate_normal(mu0, cov, n_test)
            class1_test = np.random.multivariate_normal(mu1, cov, n_test)
            X_test = np.vstack([class0_test, class1_test])
            y_test = np.array([0]*n_test + [1]*n_test)
            
            # 4. Create Adversarial Test Data (Different Attacks)
            # A: L2 Boundary Attack
            pert_l2 = np.zeros_like(X_test)
            pert_l2[:n_test] = epsilon * w_norm
            pert_l2[n_test:] = -epsilon * w_norm
            X_test_adv_l2 = X_test + pert_l2
            
            # B: L-infinity Attack (Scaled dynamically by sqrt(d) to have stable L2-equivalent strength)
            epsilon_linf = epsilon / np.sqrt(d)
            pert_linf = np.zeros_like(X_test)
            pert_linf[:n_test] = epsilon_linf * np.sign(w_norm)
            pert_linf[n_test:] = -epsilon_linf * np.sign(w_norm)
            X_test_adv_linf = X_test + pert_linf
            
            # C: Random Noise Attack
            pert_rand = np.random.randn(*X_test.shape)
            pert_rand = pert_rand / np.linalg.norm(pert_rand, axis=1, keepdims=True)
            X_test_adv_rand = X_test + epsilon * pert_rand
            
            # 5. Evaluate over different noise_std
            for i, noise_std in enumerate(noise_stds):
                # Purification function
                def purify(X, noise_scale):
                    if noise_scale == 0:
                        return X
                    X_diffused = X + np.random.normal(0, noise_scale, X.shape)
                    dist0 = np.linalg.norm(X_diffused - mu0, axis=1)
                    dist1 = np.linalg.norm(X_diffused - mu1, axis=1)
                    
                    mask0 = dist0 < dist1
                    mask1 = ~mask0
                    
                    X_pure = np.zeros_like(X_diffused)
                    X_pure[mask0] = X_diffused[mask0] + 0.5 * (mu0 - X_diffused[mask0])
                    X_pure[mask1] = X_diffused[mask1] + 0.5 * (mu1 - X_diffused[mask1])
                    return X_pure

                # Datasets to evaluate
                eval_datasets = {
                    'clean': purify(X_test, noise_std),
                    'adv_l2': purify(X_test_adv_l2, noise_std),
                    'adv_linf': purify(X_test_adv_linf, noise_std),
                    'adv_rand': purify(X_test_adv_rand, noise_std)
                }
                
                # Predict and score
                for c_name, clf in [('LDA', lda), ('MLP', mlp)]:
                    for d_name, X_eval in eval_datasets.items():
                        preds = clf.predict(X_eval)
                        acc = np.mean(preds == y_test)
                        results[d][c_name][d_name][trial, i] = acc
            
    return noise_stds, results

if __name__ == "__main__":
    print("Running multi-dimensional simulations... This may take a minute.")
    dims = [2, 10, 50]
    noise_stds, results = run_simulation(dims=dims)
    print("Simulations complete. Generating plot...")
    
    attack_styles = {
        'clean': ('Generalization Acc (Clean)', 'blue', '-'),
        'adv_l2': ('Robust Acc (L2 Attack)', 'red', '-'),
        'adv_linf': ('Robust Acc (L-inf Attack)', 'purple', '--'),
        'adv_rand': ('Robust Acc (Random Noise)', 'green', ':')
    }
    
    for scale in ["linear", "log"]:
        fig, axes = plt.subplots(len(dims), 2, figsize=(14, 5 * len(dims)), sharey=True, sharex=True)
        fig.canvas.manager.set_window_title(f'DiffPure Dimensions ({scale.capitalize()} Scale)')
        
        for row_idx, d in enumerate(dims):
            for col_idx, c_name in enumerate(['LDA', 'MLP']):
                ax = axes[row_idx, col_idx]
                ax.set_title(f'{c_name} Classifier (Dim = {d})')
                
                for atk_key, (label, color, ls) in attack_styles.items():
                    data = results[d][c_name][atk_key]
                    mean = np.mean(data, axis=0)
                    std = np.std(data, axis=0)
                    
                    ax.plot(noise_stds, mean, label=label, color=color, linewidth=2, linestyle=ls)
                    ax.fill_between(noise_stds, mean - std, mean + std, color=color, alpha=0.1)
                    
                ax.grid(True)
                ax.set_yscale(scale)
                if scale == "log":
                    ax.set_ylim([0.01, 1.2])
                else:
                    ax.set_ylim([0, 1.05])
                
                if col_idx == 0:
                    ax.set_ylabel(f'{"Log " if scale == "log" else ""}Accuracy')
                if row_idx == len(dims) - 1:
                    ax.set_xlabel(r'Diffusion Noise Scale ($\sigma$)')
                    
        # Place legend outside the plot
        axes[0, 1].legend(loc='lower left', bbox_to_anchor=(1.05, 1))
        plt.tight_layout()
        plt.suptitle(f'DiffPure Tradeoff Across Dimensions (d=2, 10, 50) [{scale} scale]', fontsize=16, y=1.02)
        
    print("Displaying plots. Close the windows to exit.")
    plt.show()
