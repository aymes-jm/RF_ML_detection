#!/usr/bin/env python3
"""GUI tkinter de détection des porteuses d'une acquisition IQ.

Le script charge un descripteur ``acquisition.json``, lit le fichier IQ
associé, calcule un spectre moyenné, puis affiche :

- le spectre avec les intervalles détectés ;
- le plancher de bruit estimé par le réseau annexe (courbe rouge et niveau
  médian dans la bande) ;
- un tableau des porteuses (fréquence centrale, bande, SNR, confiance) ;
- la possibilité d'exporter le résultat au format ``carriers.json`` du projet
  ``RF_transpondeur_characterization_with_DVB_analysis``.

Lancement :
    python gui_detect.py
    python gui_detect.py --checkpoint runs/unet_3500/best.pt
"""

from __future__ import annotations

import argparse
import queue
import secrets
import threading
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import (  # noqa: E402
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from acquisition_io import (  # noqa: E402
    Acquisition,
    compute_averaged_psd,
    load_acquisition,
    read_iq_file,
    resample_psd_to_band,
)
from carriers_io import carriers_payload, write_carriers_json  # noqa: E402
from detect_carriers import (  # noqa: E402
    predict_psd,
    resolve_settings,
)
from evaluate_unet import load_model  # noqa: E402
from noise_floor import (  # noqa: E402
    discover_noise_floor_checkpoint,
    load_noise_floor_model,
    predict_noise_floor,
)
from simulated_case import (  # noqa: E402
    build_simulated_acquisition,
    generate_training_like_case,
    match_interval_counts,
)
from simulate_transponder import SpectrumSample, save_sample  # noqa: E402
from train_unet import resolve_device  # noqa: E402


class DetectorApp:
    """Fenêtre principale de détection."""

    def __init__(
        self,
        root: tk.Tk,
        checkpoint: Path,
        noise_floor_checkpoint: Path | None = None,
    ) -> None:
        if noise_floor_checkpoint is None:
            noise_floor_checkpoint = discover_noise_floor_checkpoint()
        self.noise_floor_checkpoint = noise_floor_checkpoint
        self.noise_floor_available = bool(
            noise_floor_checkpoint is not None
            and noise_floor_checkpoint.is_file()
        )
        self.root = root
        self.root.title("Détection de porteuses — U-Net 1D")
        self.root.geometry("1400x820")
        self.root.minsize(1000, 600)

        self.checkpoint_var = tk.StringVar(value=str(checkpoint))
        self.threshold_var = tk.StringVar(value="0.70")
        self.min_bins_var = tk.StringVar(value="6")
        self.max_hole_var = tk.StringVar(value="0")
        self.path_var = tk.StringVar(value="Aucun fichier chargé")
        self.info_var = tk.StringVar(value="")
        self.floor_info_var = tk.StringVar(value="")
        self.seed_var = tk.StringVar(value="")
        self.show_floor_var = tk.BooleanVar(
            value=self.noise_floor_available
        )
        self.status_var = tk.StringVar(value="Prêt.")

        self.acquisition: Acquisition | None = None
        self.freq_hz: np.ndarray | None = None
        self.psd_db: np.ndarray | None = None
        self.n_avg: int | None = None
        self.payload: dict[str, Any] | None = None
        self.floor_db: np.ndarray | None = None
        self.simulated_sample: SpectrumSample | None = None
        self.simulated_seed: int | None = None
        self.ground_truth_hz: np.ndarray | None = None
        self._busy = False
        self._queue: queue.Queue[tuple[str, tuple[Any, ...]]] = queue.Queue()

        self._build_ui()
        self._draw_spectrum()
        self.root.after(50, self._poll_queue)
        if not self.noise_floor_available:
            self.floor_info_var.set(
                "Plancher estimé : modèle introuvable"
            )

    # ------------------------------------------------------------------
    # Construction de l'interface
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(self.root, padding=(8, 6))
        toolbar.grid(row=0, column=0, sticky="ew")
        toolbar.columnconfigure(5, weight=1)

        ttk.Button(
            toolbar,
            text="Ouvrir acquisition.json…",
            command=self.open_acquisition,
        ).grid(row=0, column=0, sticky="w")
        self.simulate_button = ttk.Button(
            toolbar,
            text="Générer un cas simulé…",
            command=self.simulate_case,
        )
        self.simulate_button.grid(
            row=0, column=1, sticky="w", padx=(6, 0)
        )
        self.save_sim_button = ttk.Button(
            toolbar,
            text="Enregistrer le cas…",
            command=self.save_simulated_case,
            state="disabled",
        )
        self.save_sim_button.grid(
            row=0, column=2, sticky="w", padx=(6, 0)
        )
        ttk.Label(
            toolbar, text="Graine (vide = aléa) :"
        ).grid(row=0, column=3, sticky="e", padx=(12, 4))
        self.seed_entry = ttk.Entry(
            toolbar, textvariable=self.seed_var, width=10
        )
        self.seed_entry.grid(row=0, column=4, sticky="w")
        ttk.Label(
            toolbar,
            textvariable=self.path_var,
            foreground="#555555",
        ).grid(row=0, column=5, columnspan=2, sticky="w", padx=(10, 0))

        ttk.Label(toolbar, text="Checkpoint :").grid(
            row=1, column=0, sticky="w", pady=(6, 0)
        )
        self.checkpoint_entry = ttk.Entry(
            toolbar, textvariable=self.checkpoint_var
        )
        self.checkpoint_entry.grid(
            row=1, column=1, columnspan=4, sticky="ew", pady=(6, 0)
        )
        self.browse_button = ttk.Button(
            toolbar, text="Parcourir…", command=self.browse_checkpoint
        )
        self.browse_button.grid(
            row=1, column=5, sticky="w", padx=(6, 0), pady=(6, 0)
        )

        params = ttk.Frame(toolbar)
        params.grid(row=2, column=0, columnspan=6, sticky="w", pady=(6, 0))
        ttk.Label(params, text="Seuil :").pack(side="left")
        self.threshold_spin = ttk.Spinbox(
            params,
            from_=0.01,
            to=0.99,
            increment=0.05,
            width=6,
            textvariable=self.threshold_var,
        )
        self.threshold_spin.pack(side="left", padx=(4, 14))
        ttk.Label(params, text="Largeur min (bins) :").pack(side="left")
        self.min_bins_spin = ttk.Spinbox(
            params,
            from_=1,
            to=100,
            width=5,
            textvariable=self.min_bins_var,
        )
        self.min_bins_spin.pack(side="left", padx=(4, 14))
        ttk.Label(params, text="Trous max (bins) :").pack(side="left")
        self.max_hole_spin = ttk.Spinbox(
            params,
            from_=0,
            to=100,
            width=5,
            textvariable=self.max_hole_var,
        )
        self.max_hole_spin.pack(side="left", padx=(4, 14))

        self.detect_button = ttk.Button(
            params, text="Détecter", command=self.detect
        )
        self.detect_button.pack(side="left", padx=(4, 8))
        self.export_button = ttk.Button(
            params,
            text="Exporter carriers.json…",
            command=self.export_carriers,
            state="disabled",
        )
        self.export_button.pack(side="left")
        self.floor_check = ttk.Checkbutton(
            params,
            text="Plancher estimé",
            variable=self.show_floor_var,
            command=self._on_toggle_floor,
        )
        self.floor_check.pack(side="left", padx=(14, 4))
        if not self.noise_floor_available:
            self.floor_check.configure(state="disabled")

        info_line = ttk.Frame(toolbar)
        info_line.grid(row=3, column=0, columnspan=7, sticky="ew", pady=(6, 0))
        ttk.Label(
            info_line,
            textvariable=self.info_var,
            foreground="#1f4e79",
        ).pack(side="left")
        floor_line = ttk.Frame(toolbar)
        floor_line.grid(row=4, column=0, columnspan=7, sticky="ew")
        ttk.Label(
            floor_line,
            textvariable=self.floor_info_var,
            foreground="#b03020",
        ).pack(side="right")

        paned = ttk.Panedwindow(self.root, orient="horizontal")
        paned.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 6))

        plot_frame = ttk.Frame(paned)
        table_frame = ttk.Frame(paned)
        paned.add(plot_frame, weight=4)
        paned.add(table_frame, weight=1)

        self.figure = Figure(figsize=(10, 5), dpi=100)
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar_plot = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar_plot.update()

        columns = ("id", "fc", "bw", "snr", "bins", "conf")
        self.table = ttk.Treeview(
            table_frame,
            columns=columns,
            show="headings",
            selectmode="browse",
        )
        headings = {
            "id": "#",
            "fc": "Fc RF (MHz)",
            "bw": "Bande (kHz)",
            "snr": "SNR (dB)",
            "bins": "Bins",
            "conf": "Confiance",
        }
        widths = {
            "id": 36,
            "fc": 105,
            "bw": 95,
            "snr": 75,
            "bins": 55,
            "conf": 75,
        }
        for column in columns:
            self.table.heading(column, text=headings[column])
            self.table.column(
                column,
                width=widths[column],
                anchor="e" if column != "id" else "center",
            )
        scrollbar = ttk.Scrollbar(
            table_frame, orient="vertical", command=self.table.yview
        )
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.table.bind("<<TreeviewSelect>>", self._highlight_selected)

        ttk.Label(
            self.root,
            textvariable=self.status_var,
            relief="sunken",
            anchor="w",
            padding=(8, 3),
        ).grid(row=2, column=0, sticky="ew")

    # ------------------------------------------------------------------
    # Chargement de l'acquisition
    # ------------------------------------------------------------------

    def open_acquisition(self) -> None:
        filename = filedialog.askopenfilename(
            title="Choisir un descripteur d'acquisition",
            filetypes=[
                ("Descripteur d'acquisition", "acquisition*.json"),
                ("JSON", "*.json"),
                ("Tous les fichiers", "*"),
            ],
        )
        if not filename:
            return
        self._open_path(Path(filename))

    def _open_path(self, path: Path) -> None:
        self.update_status("Chargement du descripteur et du signal IQ…")
        self._run_async(
            lambda: self._load_acquisition_worker(path),
            self._on_acquisition_loaded,
        )

    def _load_acquisition_worker(
        self, path: Path
    ) -> tuple[Acquisition, np.ndarray, np.ndarray, int]:
        acquisition = load_acquisition(path)
        iq = read_iq_file(acquisition)
        freq_hz, psd_db, n_avg = compute_averaged_psd(
            iq,
            acquisition.sample_rate_hz,
            bandwidth_hz=acquisition.bandwidth_hz,
        )
        freq_hz, psd_db = resample_psd_to_band(
            freq_hz,
            psd_db,
            bandwidth_hz=acquisition.bandwidth_hz,
        )
        return acquisition, freq_hz, psd_db, n_avg

    def _on_acquisition_loaded(
        self,
        result: tuple[Acquisition, np.ndarray, np.ndarray, int],
    ) -> None:
        acquisition, freq_hz, psd_db, n_avg = result
        self.acquisition = acquisition
        self.freq_hz = freq_hz
        self.psd_db = psd_db
        self.n_avg = n_avg
        self.payload = None
        self.floor_db = None
        self.simulated_sample = None
        self.simulated_seed = None
        self.ground_truth_hz = None
        self.save_sim_button.configure(state="disabled")
        self.export_button.configure(state="disabled")
        if not self.noise_floor_available:
            self.floor_info_var.set("Plancher estimé : modèle introuvable")
        elif self.show_floor_var.get():
            self.floor_info_var.set("Plancher estimé : calcul en cours…")
        else:
            self.floor_info_var.set("Plancher estimé : masqué")

        duration = (
            (acquisition.n_samples or 0) / acquisition.sample_rate_hz
            if acquisition.n_samples
            else None
        )
        self.path_var.set(str(acquisition.descriptor_path))
        duration_text = (
            f"durée = {duration:.3f} s | " if duration is not None else ""
        )
        self.info_var.set(
            f"Fs = {acquisition.sample_rate_hz / 1e6:.3f} MHz | "
            f"F0 = {acquisition.f0_hz / 1e6:.3f} MHz | "
            f"bande = {acquisition.bandwidth_hz / 1e6:.3f} MHz | "
            f"format = {acquisition.format} | "
            f"N = {acquisition.n_samples if acquisition.n_samples else '?'} | "
            f"{duration_text}moyennage = {n_avg}"
        )
        self._draw_spectrum()
        self.update_status("Spectre chargé ; détection en cours…")
        self.detect()

    # ------------------------------------------------------------------
    # Cas simulé
    # ------------------------------------------------------------------

    def simulate_case(self) -> None:
        """Génère un cas homogène avec les vues d'entraînement."""

        seed_text = self.seed_var.get().strip()
        if seed_text:
            try:
                seed = int(seed_text, 10)
            except ValueError:
                messagebox.showerror(
                    "Graine invalide",
                    "La graine doit être un entier positif, par exemple 4001.",
                )
                return
            if seed < 0:
                messagebox.showerror(
                    "Graine invalide",
                    "La graine doit être un entier positif.",
                )
                return
        else:
            seed = secrets.randbits(31)

        self.update_status(
            f"Génération d'un cas simulé (graine {seed})…"
        )
        self._run_async(
            lambda: self._simulate_worker(seed),
            self._on_simulated_case,
        )

    def _simulate_worker(self, seed: int) -> tuple[int, SpectrumSample]:
        return seed, generate_training_like_case(seed)

    def _on_simulated_case(
        self,
        result: tuple[int, SpectrumSample],
    ) -> None:
        seed, sample = result
        self.simulated_sample = sample
        self.simulated_seed = seed
        self.ground_truth_hz = sample.intervals_hz
        self.acquisition = build_simulated_acquisition(sample, seed)
        self.freq_hz = sample.freq_hz.astype(np.float64)
        self.psd_db = sample.psd_db.astype(np.float64)
        self.n_avg = int(sample.n_avg)
        self.payload = None
        self.floor_db = None
        self.export_button.configure(state="disabled")
        self.save_sim_button.configure(state="normal")
        if not self.noise_floor_available:
            self.floor_info_var.set("Plancher estimé : modèle introuvable")
        elif self.show_floor_var.get():
            self.floor_info_var.set("Plancher estimé : calcul en cours…")
        else:
            self.floor_info_var.set("Plancher estimé : masqué")

        self.path_var.set(f"Cas simulé — graine {seed}")
        ripple_text = (
            f"ondulation = {sample.ripple_pp_db:.2f} dB "
            f"({sample.ripple_cycles} cycles)"
        )
        if sample.ripple_mod_cycles > 0:
            ripple_text += (
                f" | modulation lente = {sample.ripple_mod_depth:.2f} "
                f"({sample.ripple_mod_cycles} cycles)"
            )
        self.info_var.set(
            f"Fs = {sample.config.sample_rate_hz / 1e6:.3f} MHz | "
            f"bande = {sample.config.transponder_bw_hz / 1e6:.3f} MHz | "
            f"simulation graine {seed} | "
            f"{len(sample.carriers)} porteuse(s) simulée(s) | "
            f"moyennage = {sample.n_avg} | {ripple_text}"
        )
        self._draw_spectrum()
        self.update_status(
            f"Cas simulé créé ({len(sample.carriers)} porteuse(s), "
            f"graine {seed}) ; détection en cours…"
        )
        self.detect()

    def save_simulated_case(self) -> None:
        """Enregistre la vue simulée courante au format des datasets."""

        if self.simulated_sample is None:
            return
        seed = self.simulated_seed or self.simulated_sample.sample_id
        filename = filedialog.asksaveasfilename(
            title="Enregistrer le cas simulé",
            initialfile=f"simulation_graine_{seed}.npz",
            defaultextension=".npz",
            filetypes=[("Spectre simulé", "*.npz")],
        )
        if not filename:
            return
        path = Path(filename)
        save_sample(self.simulated_sample, path)
        if self.acquisition is not None:
            self.acquisition = replace(
                self.acquisition,
                descriptor_path=path,
                signal_path=path,
            )
        if self.payload is not None:
            self.payload["source"]["signal_file"] = path.name
            self.payload["source"]["params_file"] = path.name
        self.path_var.set(str(path))
        self.update_status(f"Cas simulé enregistré : {path}")

    # ------------------------------------------------------------------
    # Détection
    # ------------------------------------------------------------------

    def _read_parameters(self) -> tuple[float, int, int]:
        try:
            threshold = float(self.threshold_var.get())
            min_bins = int(self.min_bins_var.get())
            max_hole = int(self.max_hole_var.get())
        except ValueError as exc:
            raise ValueError(
                "Seuil, largeur minimale et trous doivent être numériques."
            ) from exc
        if not 0.0 < threshold <= 1.0:
            raise ValueError("Le seuil doit être dans ]0, 1].")
        if min_bins < 1:
            raise ValueError("La largeur minimale doit être >= 1 bin.")
        if max_hole < 0:
            raise ValueError("Le nombre de trous rebouchés doit être >= 0.")
        return threshold, min_bins, max_hole

    def detect(self) -> None:
        if self.freq_hz is None or self.psd_db is None or self.acquisition is None:
            messagebox.showinfo(
                "Aucune acquisition",
                "Ouvrez d'abord un fichier acquisition.json.",
            )
            return
        try:
            threshold, min_bins, max_hole = self._read_parameters()
        except ValueError as exc:
            messagebox.showerror("Paramètres invalides", str(exc))
            return

        checkpoint = Path(self.checkpoint_var.get())
        if not checkpoint.is_file():
            messagebox.showerror(
                "Checkpoint introuvable",
                f"Le fichier n'existe pas :\n{checkpoint}",
            )
            return

        self.update_status("Chargement du modèle et détection…")
        self._run_async(
            lambda: self._detect_worker(
                checkpoint,
                threshold,
                min_bins,
                max_hole,
            ),
            self._on_detected,
        )

    def _detect_worker(
        self,
        checkpoint: Path,
        threshold: float,
        min_bins: int,
        max_hole: int,
    ) -> dict[str, Any]:
        assert self.freq_hz is not None
        assert self.psd_db is not None
        assert self.acquisition is not None

        device = resolve_device("auto")
        model, checkpoint_data = load_model(checkpoint, device)
        threshold, min_bins, max_hole = resolve_settings(
            checkpoint_data, threshold, min_bins, max_hole
        )
        probability, intervals = predict_psd(
            model,
            checkpoint_data,
            self.freq_hz,
            self.psd_db,
            threshold=threshold,
            min_interval_bins=min_bins,
            max_hole_bins=max_hole,
            transponder_start_hz=-0.5 * self.acquisition.bandwidth_hz,
            transponder_end_hz=0.5 * self.acquisition.bandwidth_hz,
            device=device,
        )
        floor_db: np.ndarray | None = None
        if self.noise_floor_available and self.noise_floor_checkpoint is not None:
            floor_model, floor_checkpoint = load_noise_floor_model(
                self.noise_floor_checkpoint, device
            )
            floor_db = predict_noise_floor(
                floor_model,
                floor_checkpoint,
                self.freq_hz,
                self.psd_db,
                transponder_start_hz=-0.5 * self.acquisition.bandwidth_hz,
                transponder_end_hz=0.5 * self.acquisition.bandwidth_hz,
                device=device,
                use_amp=device.type == "cuda",
            )["floor_db"]
        payload = carriers_payload(
            intervals_hz=intervals,
            freq_hz=self.freq_hz,
            psd_db=self.psd_db,
            probability=probability,
            transponder_start_hz=-0.5 * self.acquisition.bandwidth_hz,
            transponder_end_hz=0.5 * self.acquisition.bandwidth_hz,
            threshold=threshold,
            min_interval_bins=min_bins,
            max_hole_bins=max_hole,
            spectrum_file=self.acquisition.signal_reference,
            params_file=self.acquisition.descriptor_name,
            signal_format=self.acquisition.format,
            scale=self.acquisition.scale,
            full_scale=self.acquisition.full_scale,
            n_samples=self.acquisition.n_samples,
            duration_s=(
                self.acquisition.n_samples / self.acquisition.sample_rate_hz
                if self.acquisition.n_samples
                else None
            ),
            n_avg=self.n_avg,
            checkpoint=str(checkpoint),
            f0_hz=self.acquisition.f0_hz,
            noise_floor_db=floor_db,
        )
        return payload, floor_db

    def _floor_stats(self) -> tuple[float, float, float] | None:
        """Médiane, minimum et maximum du plancher dans la bande."""

        if self.floor_db is None:
            return None
        values = self.floor_db
        if self.acquisition is not None and self.freq_hz is not None:
            half_bw = 0.5 * self.acquisition.bandwidth_hz
            in_band = (self.freq_hz >= -half_bw) & (
                self.freq_hz <= half_bw
            )
            if np.any(in_band):
                values = self.floor_db[in_band]
        return (
            float(np.median(values)),
            float(np.min(values)),
            float(np.max(values)),
        )

    def _update_floor_info(self) -> None:
        if not self.noise_floor_available:
            self.floor_info_var.set("Plancher estimé : modèle introuvable")
            return
        if not self.show_floor_var.get():
            self.floor_info_var.set("Plancher estimé : masqué")
            return
        stats = self._floor_stats()
        if stats is None:
            self.floor_info_var.set("Plancher estimé : non calculé")
            return
        median_db, min_db, max_db = stats
        self.floor_info_var.set(
            f"Plancher estimé : médiane {median_db:+.2f} dB "
            f"(min {min_db:+.2f}, max {max_db:+.2f})"
        )

    def _on_toggle_floor(self) -> None:
        self._update_floor_info()
        if (
            self.show_floor_var.get()
            and self.floor_db is None
            and self.freq_hz is not None
            and self.acquisition is not None
        ):
            self.detect()
            return
        self._draw_spectrum()

    def _on_detected(
        self,
        result: tuple[dict[str, Any], np.ndarray | None],
    ) -> None:
        payload, floor_db = result
        self.payload = payload
        self.floor_db = floor_db
        self.export_button.configure(state="normal")
        self._fill_table()
        self._draw_spectrum()
        self._update_floor_info()
        floor_text = ""
        stats = self._floor_stats()
        if stats is not None:
            floor_text = f", plancher médian {stats[0]:+.2f} dB"
        match_text = self._match_text()
        self.update_status(
            f"{payload['n_carriers']} porteuse(s) détectée(s) — "
            f"seuil {payload['detection']['threshold']:.2f}, "
            f"min {payload['detection']['min_interval_bins']} bins, "
            f"trous {payload['detection']['max_hole_bins']}"
            f"{floor_text}{match_text}."
        )

    def _match_text(self) -> str:
        """Comparaison avec la vérité terrain du cas simulé, si présent."""

        if self.ground_truth_hz is None or self.payload is None:
            return ""
        predicted = np.asarray(
            [
                carrier["occupied_band_hz"]
                for carrier in self.payload["carriers"]
            ],
            dtype=np.float64,
        ).reshape(-1, 2)
        matched_truth, matched_pred = match_interval_counts(
            self.ground_truth_hz, predicted
        )
        n_truth = int(self.ground_truth_hz.shape[0])
        n_pred = int(predicted.shape[0])
        return (
            f", {matched_truth}/{n_truth} simulée(s) retrouvée(s), "
            f"{n_truth - matched_truth} manquée(s), "
            f"{n_pred - matched_pred} fausse(s) alarme(s)"
        )

    # ------------------------------------------------------------------
    # Affichage
    # ------------------------------------------------------------------

    def _frequency_mhz(self) -> np.ndarray:
        assert self.freq_hz is not None
        f0_hz = self.acquisition.f0_hz if self.acquisition else 0.0
        return (self.freq_hz + f0_hz) / 1e6

    def _draw_spectrum(self) -> None:
        axes = self.axes
        axes.clear()
        if self.freq_hz is None or self.psd_db is None:
            axes.text(
                0.5,
                0.5,
                "Ouvrez un fichier acquisition.json",
                ha="center",
                va="center",
                transform=axes.transAxes,
                color="#777777",
            )
            axes.set_xticks([])
            axes.set_yticks([])
            self.canvas.draw_idle()
            return

        frequency_mhz = self._frequency_mhz()
        axes.plot(
            frequency_mhz,
            self.psd_db,
            color="#1f77b4",
            linewidth=0.7,
            label="PSD",
        )
        legend_handles = [
            Line2D([], [], color="#1f77b4", linewidth=0.9, label="PSD")
        ]
        if self.floor_db is not None and self.show_floor_var.get():
            axes.plot(
                frequency_mhz,
                self.floor_db,
                color="#d62728",
                linewidth=1.8,
                zorder=4,
                label="Plancher estimé",
            )
            legend_handles.append(
                Line2D(
                    [],
                    [],
                    color="#d62728",
                    linewidth=1.8,
                    label="Plancher estimé",
                )
            )
        axes.set_xlabel(
            "Fréquence RF (MHz)"
            if self.acquisition and self.acquisition.f0_hz
            else "Fréquence (MHz)"
        )
        axes.set_ylabel("PSD moyennée (dB)")
        axes.grid(True, alpha=0.25)

        y_floor = float(np.percentile(self.psd_db, 0.5))
        y_ceil = float(np.max(self.psd_db))
        axes.set_ylim(y_floor - 2.0, y_ceil + 3.0)

        offset = self.acquisition.f0_hz if self.acquisition else 0.0
        if self.ground_truth_hz is not None:
            for start, end in self.ground_truth_hz:
                axes.axvspan(
                    (start + offset) / 1e6,
                    (end + offset) / 1e6,
                    facecolor="none",
                    edgecolor="#2ca02c",
                    linestyle="--",
                    linewidth=0.9,
                    zorder=3,
                )
            legend_handles.append(
                Patch(
                    facecolor="none",
                    edgecolor="#2ca02c",
                    linestyle="--",
                    label="Vérité terrain",
                )
            )

        carriers = self.payload["carriers"] if self.payload else []
        for carrier in carriers:
            start, end = carrier["occupied_band_hz"]
            axes.axvspan(
                (start + offset) / 1e6,
                (end + offset) / 1e6,
                color="#ff7f0e",
                alpha=0.22,
                linewidth=0,
            )
            axes.text(
                0.5 * (start + end + 2.0 * offset) / 1e6,
                y_ceil + 1.0,
                f"#{carrier['id']}",
                ha="center",
                va="bottom",
                fontsize=7,
                color="#a04000",
            )
        if carriers:
            legend_handles.append(
                Patch(
                    facecolor="#ff7f0e",
                    alpha=0.35,
                    label="Détections",
                )
            )
        if len(legend_handles) > 1:
            axes.legend(
                handles=legend_handles,
                loc="upper right",
                fontsize=8,
            )

        n_truth = (
            int(self.ground_truth_hz.shape[0])
            if self.ground_truth_hz is not None
            else None
        )
        if carriers:
            title = f"{len(carriers)} porteuse(s) détectée(s)"
            if n_truth is not None:
                title += f" / {n_truth} simulée(s)"
            axes.set_title(title, fontsize=11)
        elif self.payload is not None:
            title = "Aucune porteuse détectée"
            if n_truth is not None:
                title += f" ({n_truth} simulée(s))"
            axes.set_title(title, fontsize=11)

        self.canvas.draw_idle()

    def _fill_table(self) -> None:
        for item in self.table.get_children():
            self.table.delete(item)
        if not self.payload:
            return
        for carrier in self.payload["carriers"]:
            confidence = carrier.get("detection_confidence")
            self.table.insert(
                "",
                "end",
                iid=str(carrier["id"]),
                values=(
                    carrier["id"],
                    f"{carrier['center_freq_rf_hz'] / 1e6:.3f}",
                    f"{carrier['bandwidth_hz'] / 1e3:.1f}",
                    f"{carrier['snr_db']:.2f}",
                    carrier["support_bins"],
                    "" if confidence is None else f"{confidence:.3f}",
                ),
            )

    def _highlight_selected(self, _event: tk.Event) -> None:
        selection = self.table.selection()
        if not selection or not self.payload:
            return
        carrier_id = int(selection[0])
        carriers = self.payload["carriers"]
        if 0 <= carrier_id < len(carriers):
            self.update_status(
                f"Porteuse #{carrier_id} : "
                f"Fc = {carriers[carrier_id]['center_freq_rf_hz'] / 1e6:.4f} MHz, "
                f"bande = {carriers[carrier_id]['bandwidth_hz'] / 1e3:.1f} kHz, "
                f"SNR = {carriers[carrier_id]['snr_db']:.2f} dB."
            )

    # ------------------------------------------------------------------
    # Export et utilitaires
    # ------------------------------------------------------------------

    def export_carriers(self) -> None:
        if self.payload is None:
            messagebox.showinfo(
                "Aucune détection",
                "Lancez d'abord une détection.",
            )
            return
        initial_dir = (
            str(self.acquisition.descriptor_path.parent)
            if self.acquisition
            else "."
        )
        filename = filedialog.asksaveasfilename(
            title="Enregistrer carriers.json",
            initialdir=initial_dir,
            initialfile="carriers.json",
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
        )
        if not filename:
            return
        output_path = Path(filename)
        self._export_simulated_spectrum(output_path)
        write_carriers_json(self.payload, output_path)
        self.update_status(f"carriers.json écrit : {filename}")

    def _export_simulated_spectrum(self, carriers_path: Path) -> None:
        """Écrit le spectre simulé à côté de ``carriers.json`` si nécessaire.

        Cela garantit que le champ ``source.signal_file`` pointe vers un
        fichier existant, sans imposer un enregistrement préalable.
        """

        if self.simulated_sample is None or self.acquisition is None:
            return
        current = self.acquisition.descriptor_path
        if current.is_file():
            return
        spectrum_path = carriers_path.with_name(
            f"{carriers_path.stem}_spectrum.npz"
        )
        save_sample(self.simulated_sample, spectrum_path)
        self.acquisition = replace(
            self.acquisition,
            descriptor_path=spectrum_path,
            signal_path=spectrum_path,
        )
        if self.payload is not None:
            self.payload["source"]["signal_file"] = spectrum_path.name
            self.payload["source"]["params_file"] = spectrum_path.name
        self.path_var.set(str(spectrum_path))
        self.update_status(
            f"Spectre simulé écrit : {spectrum_path}"
        )

    def browse_checkpoint(self) -> None:
        filename = filedialog.askopenfilename(
            title="Choisir un checkpoint",
            filetypes=[("PyTorch", "*.pt"), ("Tous les fichiers", "*")],
        )
        if filename:
            self.checkpoint_var.set(filename)

    def update_status(self, message: str) -> None:
        self.status_var.set(message)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        for widget in (
            self.detect_button,
            self.browse_button,
            self.threshold_spin,
            self.min_bins_spin,
            self.max_hole_spin,
            self.checkpoint_entry,
            self.floor_check,
            self.simulate_button,
            self.seed_entry,
            self.save_sim_button,
        ):
            widget.configure(state=state)
        if not busy:
            self.floor_check.configure(
                state="normal" if self.noise_floor_available else "disabled"
            )
            self.save_sim_button.configure(
                state=(
                    "normal" if self.simulated_sample is not None else "disabled"
                )
            )
        if not busy and self.payload is not None:
            self.export_button.configure(state="normal")
        else:
            self.export_button.configure(state="disabled")

    def _run_async(
        self,
        function: Callable[[], Any],
        on_success: Callable[[Any], None],
    ) -> None:
        if self._busy:
            return
        self._set_busy(True)

        def worker() -> None:
            try:
                result = function()
            except Exception as exc:  # noqa: BLE001 - remonté dans l'UI
                self._queue.put(("error", (exc, traceback.format_exc())))
            else:
                self._queue.put(("success", (result, on_success)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_queue(self) -> None:
        """Traite les résultats des fils de calcul sur le fil Tk principal."""

        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                break
            if kind == "success":
                self._finish(*payload)
            else:
                self._show_error(*payload)
        self.root.after(50, self._poll_queue)

    def _finish(
        self,
        result: Any,
        on_success: Callable[[Any], None],
    ) -> None:
        self._set_busy(False)
        try:
            on_success(result)
        except Exception as exc:  # noqa: BLE001
            self._show_error(exc, traceback.format_exc())

    def _show_error(self, error: Exception, details: str) -> None:
        self._set_busy(False)
        self.update_status(f"Erreur : {error}")
        messagebox.showerror(
            "Erreur",
            f"{error}\n\n{details[-2000:]}",
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GUI tkinter de détection des porteuses d'une acquisition IQ."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/unet_2500/best.pt"),
    )
    parser.add_argument(
        "--acquisition",
        type=Path,
        default=None,
        help="Descripteur acquisition.json à ouvrir au démarrage.",
    )
    parser.add_argument(
        "--noise-floor-checkpoint",
        type=Path,
        default=None,
        help=(
            "Checkpoint de l'estimateur de plancher de bruit. Par défaut, "
            "runs/noise_floor_4500/best.pt est recherché, puis le run "
            "noise_floor* le plus récent. La case « Plancher estimé » "
            "contrôle l'affichage et son utilisation dans l'export."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    root = tk.Tk()
    app = DetectorApp(
        root,
        args.checkpoint,
        noise_floor_checkpoint=args.noise_floor_checkpoint,
    )
    if args.acquisition is not None:
        root.after(100, lambda: app._open_path(args.acquisition))
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
