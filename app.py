"""Flask web interface for the AGA-based Multi-Criteria Recommender System."""
import json
import os
import shutil
import threading
import uuid

import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, session, abort, send_from_directory

from mcrs.data import load_dataset, CRITERIA
from mcrs.model import predict
from mcrs.aga import AGAConfig
from mcrs.experiment import run_experiment
from mcrs.cf import multi_criteria_model

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "data", "yahoo_movies_multicriteria.csv")
DEFAULT_RESULTS = os.path.join(HERE, "results", "results.json")
RUNS_DIR = os.path.join(HERE, "static", "results", "runs")
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", "/tmp/mcrs_uploads")

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-me-in-production")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

_cache = {}
_lock = threading.Lock()


# ---------- helpers ----------
def dataset_path():
    p = session.get("dataset_path")
    return p if p and os.path.exists(p) else DEFAULT_DATA


def dataset_name():
    return session.get("dataset_name", "Yahoo! Movies multi-criteria dataset")


def get_dataset():
    path = dataset_path()
    with _lock:
        if _cache.get("data_path") != path:
            df, report = load_dataset(path)
            _cache.update(data_path=path, df=df, report=report, recommender=None, rec_path=None)
        return _cache["df"], _cache["report"]


def get_recommender():
    df, _ = get_dataset()
    with _lock:
        if _cache.get("rec_path") != _cache["data_path"]:
            _cache["recommender"] = multi_criteria_model(k=30).fit(df)
            _cache["rec_path"] = _cache["data_path"]
        return _cache["recommender"]


def load_results(run_id=None):
    if run_id:
        path = os.path.join(RUNS_DIR, run_id, "results.json")
        chart_base = f"results/runs/{run_id}/"
    else:
        last = session.get("last_run")
        if last and os.path.exists(os.path.join(RUNS_DIR, last, "results.json")):
            return load_results(last)
        path, chart_base = DEFAULT_RESULTS, "results/"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        res = json.load(f)
    res["chart_base"] = chart_base
    res["run_id"] = run_id
    return res


def current_weights():
    res = load_results()
    if not res:
        return np.full(len(CRITERIA), 1 / len(CRITERIA))
    w = res["models"][-1]["weights"]
    return np.array([w[c] for c in CRITERIA])


@app.context_processor
def inject_globals():
    return {"criteria": CRITERIA, "dataset_label": dataset_name()}


# ---------- pages ----------
@app.route("/")
def index():
    _, report = get_dataset()
    return render_template("index.html", report=report, results=load_results())


@app.route("/dataset", methods=["GET", "POST"])
def dataset():
    if request.method == "POST":
        if request.form.get("reset"):
            session.pop("dataset_path", None)
            session.pop("dataset_name", None)
            session.pop("last_run", None)
            flash("Switched back to the Yahoo! Movies dataset.", "info")
            return redirect(url_for("dataset"))
        f = request.files.get("file")
        if not f or not f.filename.lower().endswith(".csv"):
            flash("Please choose a .csv file.", "danger")
            return redirect(url_for("dataset"))
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}.csv")
        f.save(path)
        try:
            load_dataset(path)
        except Exception as e:  # noqa: BLE001 - show validation problem to the user
            os.remove(path)
            flash(f"Could not use that file: {e}", "danger")
            return redirect(url_for("dataset"))
        session["dataset_path"] = path
        session["dataset_name"] = f.filename
        session.pop("last_run", None)
        flash(f"Loaded {f.filename}. Run the experiment to optimise weights on it.", "success")
        return redirect(url_for("dataset"))

    df, report = get_dataset()
    dist = {c: [int((df[c] == v).sum()) for v in range(1, 6)] for c in ["overall"] + CRITERIA}
    sample = df.head(15).to_dict("records")
    return render_template("dataset.html", report=report, dist=dist, sample=sample,
                           using_default=dataset_path() == DEFAULT_DATA)


@app.route("/experiment", methods=["GET", "POST"])
def experiment():
    defaults = AGAConfig()
    if request.method == "POST":
        try:
            cfg = AGAConfig(
                population_size=_bounded(request.form, "population_size", int, 10, 200),
                generations=_bounded(request.form, "generations", int, 10, 500),
                crossover_rate=_bounded(request.form, "crossover_rate", float, 0.0, 1.0),
                mutation_rate=_bounded(request.form, "mutation_rate", float, 0.0, 1.0),
                mutation_rate_max=_bounded(request.form, "mutation_rate_max", float, 0.0, 1.0),
                threshold=_bounded(request.form, "threshold", float, 0.0, 1.0),
                patience=_bounded(request.form, "patience", int, 1, 50),
                seed=_bounded(request.form, "seed", int, 0, 10**6),
            )
        except ValueError as e:
            flash(str(e), "danger")
            return redirect(url_for("experiment"))
        if cfg.mutation_rate_max < cfg.mutation_rate:
            cfg.mutation_rate_max = cfg.mutation_rate
        df, _ = get_dataset()
        run_id = uuid.uuid4().hex[:10]
        _prune_runs()
        run_experiment(df, cfg, out_dir=os.path.join(RUNS_DIR, run_id))
        session["last_run"] = run_id
        return redirect(url_for("results", run_id=run_id))
    return render_template("experiment.html", d=defaults)


@app.route("/results")
@app.route("/results/<run_id>")
def results(run_id=None):
    if run_id and not run_id.isalnum():
        abort(404)
    res = load_results(run_id)
    if res is None:
        flash("No results yet. Run the experiment first.", "info")
        return redirect(url_for("experiment"))
    return render_template("results.html", res=res)


@app.route("/results/<run_id>/predictions.csv")
def download_predictions(run_id):
    if not run_id.isalnum():
        abort(404)
    return send_from_directory(os.path.join(RUNS_DIR, run_id), "test_predictions.csv", as_attachment=True)


@app.route("/recommend")
def recommend():
    df, _ = get_dataset()
    user_counts = df.groupby("UserID").size().sort_values(ascending=False)
    example_users = user_counts.head(30).index.tolist()
    uid = request.args.get("user", type=int)
    top_n = min(max(request.args.get("n", 10, type=int), 1), 50)
    recs, history = None, None
    if uid is not None:
        rec = get_recommender()
        if uid not in rec.u_index:
            flash(f"User {uid} is not in the dataset.", "warning")
        else:
            w = current_weights()
            eq = np.full(len(CRITERIA), 1 / len(CRITERIA))
            C = np.column_stack([rec.predict_user_all(uid, c) for c in CRITERIA])
            rated = rec.mask[rec.u_index[uid]]
            score = predict(C, w)
            order = [i for i in np.argsort(-score) if not rated[i]][:top_n]
            recs = [{"item": int(rec.items[i]),
                     "criteria": {c: round(float(C[i, k]), 2) for k, c in enumerate(CRITERIA)},
                     "aga": round(float(score[i]), 3),
                     "equal": round(float(predict(C[i], eq)), 3)} for i in order]
            h = df[df["UserID"] == uid]
            history = {"count": len(h),
                       "means": {c: round(float(h[c].mean()), 2) for c in ["overall"] + CRITERIA},
                       "rows": h.sort_values("overall", ascending=False).head(8).to_dict("records")}
    return render_template("recommend.html", uid=uid, n=top_n, recs=recs, history=history,
                           example_users=example_users, weights=dict(zip(CRITERIA, current_weights().round(4))))


@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    w = current_weights()
    eq = np.full(len(CRITERIA), 1 / len(CRITERIA))
    values, out = {c: 4 for c in CRITERIA}, None
    if request.method == "POST":
        try:
            values = {c: _bounded(request.form, c, float, 1, 5) for c in CRITERIA}
        except ValueError as e:
            flash(str(e), "danger")
            return redirect(url_for("predict_page"))
        x = np.array([values[c] for c in CRITERIA])
        out = {"aga": round(float(predict(x, w)), 3), "equal": round(float(predict(x, eq)), 3),
               "contrib": {c: round(float(w[k] * x[k]), 3) for k, c in enumerate(CRITERIA)}}
    return render_template("predict.html", values=values, out=out, weights=dict(zip(CRITERIA, w.round(4))))


@app.route("/about")
def about():
    return render_template("about.html")


# ---------- utils ----------
def _bounded(form, key, cast, lo, hi):
    try:
        v = cast(form.get(key, ""))
    except (TypeError, ValueError):
        raise ValueError(f"{key.replace('_', ' ').capitalize()} must be a number.")
    if not lo <= v <= hi:
        raise ValueError(f"{key.replace('_', ' ').capitalize()} must be between {lo} and {hi}.")
    return v


def _prune_runs(keep=30):
    if not os.path.isdir(RUNS_DIR):
        return
    runs = sorted((os.path.join(RUNS_DIR, d) for d in os.listdir(RUNS_DIR)), key=os.path.getmtime)
    for d in runs[:-keep]:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    app.run(debug=True)
