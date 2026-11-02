import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# donnees : X de taille I x N
data_in = pd.read_csv('./diabetes.txt', sep='\t')
features = list(data_in.columns[:-1])
data = np.asarray(data_in, dtype=float)
X_all, outcome = data[:, :-1], data[:, -1]
N = X_all.shape[1]
P = 2
groups = [('diabetic', 1), ('non-diabetic', 0)]

# zeros = valeurs manquantes
missing = [features.index(n) for n in
           ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']]


def pca(X, P):
    I = X.shape[0]
    M = X.mean(axis=0) # 1. moyenne M
    X_t = X - M # 2. donnees centrees
    Sigma = np.matmul(X_t.T, X_t) / I # 3. covariance Sigma
    eigval, U = np.linalg.eigh(Sigma) # 4. valeurs / vecteurs propres
    eigval, U = eigval[::-1], U[:, ::-1] # tri decroissant
    U_P = U[:, :P] # P plus grandes valeurs propres
    U_P = U_P * np.sign(U_P[np.argmax(np.abs(U_P), axis=0), np.arange(P)]) # signe fixe
    Y_t = np.matmul(X_t, U_P) # 5. projection
    X_hat = np.matmul(Y_t, U_P.T) + M # 6. post-traitement
    return Y_t, X_hat, eigval


res = {}
for name, label in groups:
    Xg = X_all[outcome == label].copy()
    for j in missing: # zeros -> moyenne
        zero = (Xg[:, j] == 0)
        Xg[zero, j] = np.mean(Xg[~zero, j])
    Y_t, X_hat, eigval = pca(Xg, P)
    ratio = eigval / np.sum(eigval) # variance expliquee
    res[name] = {'I': len(Xg), 'Y': Y_t, 'X_hat': X_hat, 'ratio': ratio, 'cum': np.cumsum(ratio)}

# graphiques
plt.style.use('dark_background')
colors = {'diabetic': '#ff7a00', 'non-diabetic': '#b266ff'}
alpha_bar = {'diabetic': 0.85, 'non-diabetic': 0.55}
alpha_pts = {'diabetic': 0.70, 'non-diabetic': 0.30}
noms = {'diabetic': 'Diabétiques', 'non-diabetic': 'Non diabétiques'}

fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey='row')
for k, (name, label) in enumerate(groups):
    r = res[name]
    ax = axes[0, k]
    bars = ax.bar(np.arange(1, N + 1), 100 * r['ratio'], color=colors[name], alpha=alpha_bar[name])
    ax.bar_label(bars, fmt='%.0f %%')
    ax.set_xlabel('Composante principale')
    ax.set_ylabel('Variance expliquée (%)')
    ax.set_title('%s (%d patients)' % (noms[name], r['I']))
    ax = axes[1, k]
    x1 = r['Y'][:, 0]
    ax.scatter(x1, r['Y'][:, 1], s=16, alpha=alpha_pts[name], color=colors[name],
               edgecolor='none')
    hi = np.percentile(x1, 99) # coupe a droite : 99e percentile
    pad = 0.05 * (hi - x1.min())
    ax.set_xlim(x1.min() - pad, hi + pad)
    ax.text(0.98, 0.02, '%d patients hors cadre' % np.sum(x1 > ax.get_xlim()[1]),
            transform=ax.transAxes, ha='right', fontsize=9, color='#ffe600')
    ax.set_xlabel('Composante 1 (%.0f %% de la variance)' % (100 * r['ratio'][0]))
    ax.set_ylabel('Composante 2 (%.0f %% de la variance)' % (100 * r['ratio'][1]))
    ax.set_title('%s : %.0f %% de la variance gardée en 2D' % (noms[name], 100 * r['cum'][1]))
for ax in axes.flat:
    ax.grid(alpha=0.25, linestyle=':')
fig.suptitle('ACP : de 8 dimensions à 2')
fig.tight_layout()
fig.savefig('pca_results.png', dpi=150)
plt.show()
