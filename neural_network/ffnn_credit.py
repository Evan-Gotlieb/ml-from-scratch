import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

dossier = os.path.dirname(os.path.abspath(__file__))
chemin = os.path.join(dossier, 'UCI_Credit_Card.csv')
if not os.path.exists(chemin):
    chemin = 'UCI_Credit_Card.csv'
data = pd.read_csv(chemin).values.astype(float)  # 30000 lignes x 25 colonnes
X_all = data[:, 1:24]  # 23 variables explicatives (on enleve ID)
y_all = data[:, 24].astype(int)  # 1 = defaut, 0 = pas de defaut
J = 2  # deux classes

# ---------------------------------------------------------------- hyperparametres
K = 10  # neurones de la couche cachee
alpha1 = alpha2 = 3e-4  # pas d'apprentissage (W et V)
threshold = 0.05  # arret quand |variation de E| passe sous ce seuil
scale = 0.1  # taille des poids initiaux aleatoires
max_iter = 20000
part_train = 0.8  # 80 % entrainement, 20 % test
np.random.seed(0)

# ---------------------------------------------------------------- 2. 80 % / 20 %
ordre = np.random.permutation(len(X_all))
n_train = int(part_train * len(X_all))
idx_train, idx_test = ordre[:n_train], ordre[n_train:]
X_train_brut, y_train = X_all[idx_train], y_all[idx_train]
X_test_brut, y_test = X_all[idx_test], y_all[idx_test]

# mise a l'echelle (moyenne 0, ecart-type 1) : les moyennes et ecarts-types viennent du train seulement
moy, ecart = X_train_brut.mean(axis=0), X_train_brut.std(axis=0)
X_train = (X_train_brut - moy) / ecart
X_test = (X_test_brut - moy) / ecart
Y_train = np.eye(J)[y_train]  # codage one-hot (I x J)
I, N = X_train.shape


# ---------------------------------------------------------------- 3. reseau
def extend(A):
    return np.hstack([np.ones((A.shape[0], 1)), A])  # colonne de 1 = biais


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fwp(X_bar, V, W):
    X_bbar = np.matmul(X_bar, V)  # X barre barre = X barre . V
    F = sigmoid(X_bbar)  # couche cachee
    F_bar = extend(F)  # F barre = [1 F]
    F_bbar = np.matmul(F_bar, W)  # F barre barre = F barre . W
    G = sigmoid(F_bbar)  # couche de sortie
    return X_bbar, F, F_bar, F_bbar, G


def error(G, Y):
    return 0.5 * np.sum((G - Y) ** 2)  # SSE = somme des carres / 2


def bp(X_bar, F, F_bar, G, Y, V, W):
    delta = (G - Y) * G * (1 - G)  # (g - y) g (1 - g)
    dW = np.matmul(F_bar.T, delta)  # dE/dw_kj
    dV = np.matmul(X_bar.T, np.matmul(delta, W[1:].T) * F * (1 - F))  # dE/dv_nk
    return V - alpha2 * dV, W - alpha1 * dW  # mise a jour simultanee


def predict(G):
    return np.argmax(G, axis=1)  # classe = sortie la plus forte


# ---------------------------------------------------------------- 4. entrainement
X_bar_train = extend(X_train)
V = scale * np.random.randn(N + 1, K)
W = scale * np.random.randn(K + 1, J)
X_bbar, F, F_bar, F_bbar, G = fwp(X_bar_train, V, W)
E_hist, dE, itera = [error(G, Y_train)], 1e5, 0
while abs(dE) > threshold and itera < max_iter:
    itera += 1
    V, W = bp(X_bar_train, F, F_bar, G, Y_train, V, W)  # back propagation
    X_bbar, F, F_bar, F_bbar, G = fwp(X_bar_train, V, W)  # forward propagation
    E_hist.append(error(G, Y_train))
    dE = E_hist[-1] - E_hist[-2]

print('Entrainement : %d clients, test : %d clients, %d variables, K = %d neurones caches'
      % (len(X_train), len(X_test), N, K))
print('Convergence en %d iterations : E passe de %.1f a %.1f (E decroit toujours : %s)'
      % (itera, E_hist[0], E_hist[-1], bool(np.all(np.diff(E_hist) <= 1e-9))))
print('V optimal : %s, W optimal : %s\n' % (V.shape, W.shape))


# ---------------------------------------------------------------- 5. test et metriques
def evaluer(X, y):
    y_hat = predict(fwp(extend(X), V, W)[4])
    TP = int(np.sum((y_hat == 1) & (y == 1)))
    TN = int(np.sum((y_hat == 0) & (y == 0)))
    FP = int(np.sum((y_hat == 1) & (y == 0)))
    FN = int(np.sum((y_hat == 0) & (y == 1)))
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if TP + FP > 0 else 0.0
    recall = TP / (TP + FN) if TP + FN > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return TP, TN, FP, FN, accuracy, precision, recall, f1


TP, TN, FP, FN, accuracy, precision, recall, f1 = evaluer(X_test, y_test)
acc_train = evaluer(X_train, y_train)[4]
print('--- Resultats sur les %d clients de test ---' % len(y_test))
print('TP = %d (defauts bien detectes)   FN = %d (defauts rates)' % (TP, FN))
print('FP = %d (fausses alertes)         TN = %d (bons payeurs bien reconnus)' % (FP, TN))
print('Accuracy  = %.4f' % accuracy)
print('Precision = %.4f' % precision)
print('Recall    = %.4f' % recall)
print('F1-score  = %.4f' % f1)
print('\nPour comparer : accuracy sur le train = %.4f, et predire toujours "pas de defaut" donnerait %.4f'
      % (acc_train, np.mean(y_test == 0)))

# ---------------------------------------------------------------- graphiques
plt.style.use('dark_background')
VERT, ROUGE, BLEU, ORANGE, CYAN = '#39ff14', '#ff3b5c', '#2d9bff', '#ffb000', '#00ffd0'
fr = lambda v, d=1: ('%.*f' % (d, v)).replace('.', ',')
milliers = lambda n: f'{int(n):,}'.replace(',', ' ')
noms = ['Pas de défaut', 'Défaut']

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 11))

# 1. repartition des classes
larg = 0.38
pos = np.arange(2)
for k, (nom, ys, couleur) in enumerate([('Entraînement', y_train, BLEU), ('Test', y_test, ORANGE)]):
    nb = np.array([np.sum(ys == 0), np.sum(ys == 1)])
    barres = ax1.bar(pos + (k - 0.5) * larg, nb, larg, color=couleur, alpha=0.85, label='%s (%s clients)' % (nom, milliers(len(ys))))
    for b, v in zip(barres, nb):
        ax1.text(b.get_x() + b.get_width() / 2, v + 250, '%s\n(%s %%)' % (milliers(v), fr(100 * v / len(ys))),
                 ha='center', fontsize=10)
ax1.set_xticks(pos)
ax1.set_xticklabels(['Pas de défaut (classe zéro)', 'Défaut (classe un)'])
ax1.set_ylabel('Nombre de clients')
ax1.set_ylim(0, 22000)
ax1.set_title('Données : répartition des clients selon le défaut de paiement')
ax1.legend(loc='upper right')

# 2. convergence
ax2.plot(np.arange(len(E_hist)), E_hist, color=CYAN, linewidth=2)
ax2.set_xlabel('Numéro de l\'itération')
ax2.set_ylabel('Erreur totale E sur l\'entraînement')
ax2.set_title('Convergence : E diminue à chaque itération (%s itérations)' % milliers(itera))

# 3. matrice de confusion (test)
cm = np.array([[TN, FP], [FN, TP]])
couleurs = np.array([[VERT, ROUGE], [ROUGE, VERT]])
textes = [['Vrais négatifs (TN)', 'Faux positifs (FP)'],
          ['Faux négatifs (FN)', 'Vrais positifs (TP)']]
ax3.imshow(np.zeros((2, 2)), cmap='gray', vmin=0, vmax=1)
for i in range(2):
    for j in range(2):
        ax3.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=couleurs[i, j], alpha=0.22,
                                    edgecolor=couleurs[i, j], linewidth=2))
        ax3.text(j, i - 0.06, milliers(cm[i, j]), ha='center', va='center', fontsize=28, fontweight='bold')
        ax3.text(j, i + 0.24, textes[i][j], ha='center', va='center', fontsize=11)
ax3.set_xticks([0, 1])
ax3.set_xticklabels(['Prédit : pas de défaut', 'Prédit : défaut'])
ax3.set_yticks([0, 1])
ax3.set_yticklabels(['Réel :\npas de défaut', 'Réel :\ndéfaut'])
ax3.set_title('Matrice de confusion sur les %s clients de test' % milliers(len(y_test)))
for s in ax3.spines.values():
    s.set_visible(False)
ax3.tick_params(length=0)

# 4. quatre metriques
labels = ['Exactitude\n(accuracy)', 'Précision\n(precision)', 'Rappel\n(recall)', 'Score F1\n(F1-score)']
valeurs = [accuracy, precision, recall, f1]
barres = ax4.bar(labels, [100 * v for v in valeurs], color=[BLEU, VERT, ORANGE, CYAN], alpha=0.9, width=0.55)
for b, v in zip(barres, valeurs):
    ax4.text(b.get_x() + b.get_width() / 2, 100 * v + 1.5, '%s %%' % fr(100 * v), ha='center', fontsize=14,
             fontweight='bold')
ax4.set_ylim(0, 100)
ax4.set_ylabel('Pourcentage sur les clients de test')
ax4.set_title('Performance sur les données de test')

for ax in (ax1, ax4):
    ax.grid(alpha=0.25, linestyle=':')
ax2.minorticks_on()
ax2.grid(which='major', alpha=0.55, linestyle='-', linewidth=0.8)
ax2.grid(which='minor', alpha=0.22, linestyle=':', linewidth=0.6)
fig.suptitle('Prédiction de défaut de crédit : %d neurones cachés, pas d\'apprentissage de %s, '
             '%s clients pour apprendre et %s pour tester'
             % (K, fr(alpha1, 4), milliers(len(y_train)), milliers(len(y_test))), fontsize=15)
fig.tight_layout()
fig.savefig(os.path.join(dossier, 'ffnn_credit_results.png'), dpi=150)
plt.show()
