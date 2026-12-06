"""
Hidden Markov Model Smoother
=============================
Applies temporal smoothing to a stream of per-frame letter predictions
using a simple HMM with the Viterbi algorithm.

This reduces "flickering" between letters by considering transition
probabilities — e.g., P(B→B) >> P(B→Q) for a sustained gesture.

Usage:
    smoother = HMMSmoother(labels)
    smoothed_label = smoother.smooth(raw_prediction_index)
"""
import numpy as np


class HMMSmoother:
    """
    Lightweight HMM for temporal prediction smoothing.

    Uses a hand-crafted transition matrix where self-transitions
    are heavily favored (persistence prior), plus uniform emission
    tied to classifier confidence.
    """

    def __init__(self, labels, self_transition_prob=0.40, window_size=5):
        """
        Parameters
        ----------
        labels : list[str]
            Ordered list of class labels.
        self_transition_prob : float
            Probability of staying in the same state (default 0.85).
        window_size : int
            Number of recent observations for Viterbi decoding.
        """
        self.labels = labels
        self.n_states = len(labels)
        self.window_size = window_size

        # ── Transition matrix A ──────────────────────────
        # Diagonal = self_transition_prob, off-diagonal = uniform remainder
        off_diag = (1.0 - self_transition_prob) / max(self.n_states - 1, 1)
        self.A = np.full((self.n_states, self.n_states), off_diag)
        np.fill_diagonal(self.A, self_transition_prob)

        # ── Initial state distribution (uniform) ─────────
        self.pi = np.full(self.n_states, 1.0 / self.n_states)

        # ── Observation buffer ───────────────────────────
        self.observation_buffer = []
        self.confidence_buffer = []

    def _emission_prob(self, state, observation, confidence):
        """
        Emission probability: P(observation | state).
        Uses classifier confidence as a soft indicator.
        """
        if state == observation:
            return confidence
        else:
            return (1.0 - confidence) / max(self.n_states - 1, 1)

    def viterbi_decode(self, observations, confidences):
        """
        Run Viterbi algorithm on a sequence of observations.

        Parameters
        ----------
        observations : list[int]
            Sequence of predicted class indices.
        confidences : list[float]
            Corresponding prediction confidences.

        Returns
        -------
        int
            Most likely final state index.
        """
        T = len(observations)
        if T == 0:
            return 0

        # Viterbi tables
        V = np.zeros((T, self.n_states))     # log-probability
        B = np.zeros((T, self.n_states), dtype=int)  # backpointer

        # Initialization (t=0)
        for s in range(self.n_states):
            emit = self._emission_prob(s, observations[0], confidences[0])
            V[0, s] = np.log(self.pi[s] + 1e-10) + np.log(emit + 1e-10)

        # Recursion
        for t in range(1, T):
            for s in range(self.n_states):
                emit = self._emission_prob(s, observations[t], confidences[t])
                log_emit = np.log(emit + 1e-10)

                trans_probs = V[t - 1] + np.log(self.A[:, s] + 1e-10)
                best_prev = np.argmax(trans_probs)

                V[t, s] = trans_probs[best_prev] + log_emit
                B[t, s] = best_prev

        # Termination: best final state
        best_last = np.argmax(V[T - 1])

        # Backtrace (we only need the last state for real-time use)
        return int(best_last)

    def smooth(self, prediction_index, confidence=0.9):
        """
        Add a new frame prediction and return the smoothed label.

        Parameters
        ----------
        prediction_index : int
            Raw classifier prediction (class index).
        confidence : float
            Classifier confidence for this prediction.

        Returns
        -------
        str
            Smoothed label string.
        int
            Smoothed label index.
        """
        self.observation_buffer.append(prediction_index)
        self.confidence_buffer.append(confidence)

        # Keep only the last `window_size` observations
        if len(self.observation_buffer) > self.window_size:
            self.observation_buffer.pop(0)
            self.confidence_buffer.pop(0)

        # Run Viterbi on the buffer
        smoothed_idx = self.viterbi_decode(
            self.observation_buffer, self.confidence_buffer
        )

        return self.labels[smoothed_idx], smoothed_idx

    def reset(self):
        """Clear the observation buffer."""
        self.observation_buffer.clear()
        self.confidence_buffer.clear()
