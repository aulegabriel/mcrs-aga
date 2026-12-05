"""User-based collaborative filtering (k-nearest neighbours, mean-centred cosine).

Used for two things:
  * the conventional single-criteria baseline (predicts the overall rating directly);
  * predicting each criterion rating for items a user has not rated, so the
    multi-criteria model (Equation 1) can make recommendations for unseen items.
"""
import numpy as np

from .data import CRITERIA, RATING_MIN, RATING_MAX


class UserKNN:
    def __init__(self, k=30, columns=("overall",), similarity_columns=None):
        self.k = k
        self.columns = list(columns)
        self.similarity_columns = list(similarity_columns or columns)

    def fit(self, df):
        self.users = np.sort(df["UserID"].unique())
        self.items = np.sort(df["ItemID"].unique())
        self.u_index = {u: i for i, u in enumerate(self.users)}
        self.i_index = {it: i for i, it in enumerate(self.items)}
        ui = df["UserID"].map(self.u_index).to_numpy()
        ii = df["ItemID"].map(self.i_index).to_numpy()
        U, I = len(self.users), len(self.items)

        self.mask = np.zeros((U, I), dtype=bool)
        self.mask[ui, ii] = True
        self.R, self.user_mean, self.item_mean = {}, {}, {}
        for col in set(self.columns) | set(self.similarity_columns):
            M = np.zeros((U, I), dtype=np.float32)
            M[ui, ii] = df[col].to_numpy(dtype=np.float32)
            self.R[col] = M
            counts_u = self.mask.sum(1)
            counts_i = self.mask.sum(0)
            self.user_mean[col] = np.where(counts_u > 0, M.sum(1) / np.maximum(counts_u, 1), np.nan)
            self.item_mean[col] = np.where(counts_i > 0, M.sum(0) / np.maximum(counts_i, 1), np.nan)
        self.global_mean = {c: float(df[c].mean()) for c in self.R}
        self.raters = [np.flatnonzero(self.mask[:, i]) for i in range(I)]

        # Multi-criteria similarity: mean-centred ratings of all similarity columns side by side
        blocks = [(self.R[c] - self.user_mean[c][:, None]) * self.mask for c in self.similarity_columns]
        Z = np.hstack(blocks).astype(np.float32)
        norms = np.linalg.norm(Z, axis=1)
        norms[norms == 0] = 1
        S = (Z @ Z.T) / np.outer(norms, norms)
        np.fill_diagonal(S, 0)
        self.S = S.astype(np.float32)
        return self

    def _fallback(self, col, u, i):
        if u is not None:
            return self.user_mean[col][u]
        if i is not None:
            return self.item_mean[col][i]
        return self.global_mean[col]

    def predict_pairs(self, user_ids, item_ids, col):
        out = np.empty(len(user_ids), dtype=float)
        R, mu = self.R[col], self.user_mean[col]
        for n, (uid, iid) in enumerate(zip(user_ids, item_ids)):
            u = self.u_index.get(uid)
            i = self.i_index.get(iid)
            if u is None or i is None:
                out[n] = self._fallback(col, u, i)
                continue
            raters = self.raters[i]
            raters = raters[raters != u]
            out[n] = self._predict_one(u, i, raters, R, mu)
        return np.clip(out, RATING_MIN, RATING_MAX)

    def _predict_one(self, u, i, raters, R, mu):
        if len(raters) == 0:
            return mu[u]
        sims = self.S[u, raters]
        if len(raters) > self.k:
            top = np.argpartition(-sims, self.k)[: self.k]
            raters, sims = raters[top], sims[top]
        keep = sims > 0
        if not keep.any():
            return mu[u]
        raters, sims = raters[keep], sims[keep]
        dev = R[raters, i] - mu[raters]
        return mu[u] + float(np.dot(sims, dev) / np.sum(np.abs(sims)))

    def predict_user_all(self, uid, col):
        """Predict col for every item for one user (used for recommendation lists)."""
        u = self.u_index[uid]
        R, mu = self.R[col], self.user_mean[col]
        preds = np.empty(len(self.items))
        for i in range(len(self.items)):
            raters = self.raters[i]
            raters = raters[raters != u]
            preds[i] = self._predict_one(u, i, raters, R, mu)
        return np.clip(preds, RATING_MIN, RATING_MAX)


def single_criteria_model(k=30):
    return UserKNN(k=k, columns=["overall"], similarity_columns=["overall"])


def multi_criteria_model(k=30):
    return UserKNN(k=k, columns=CRITERIA, similarity_columns=CRITERIA)
