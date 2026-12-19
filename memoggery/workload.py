"""Executable workloads with deterministic verifiers."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional, Protocol, runtime_checkable

from .types import EpisodeSpec, SessionSpec, TurnSpec


@dataclass(frozen=True)
class VerifierResult:
    """Deterministic checkpoint verification outcome."""

    passed: bool
    score: float
    detail: str


@runtime_checkable
class Workload(Protocol):
    """Executable workload environment paired with an ``EpisodeSpec``."""

    @property
    def episode(self) -> EpisodeSpec: ...

    def prepare_workspace(self) -> Path: ...

    def verify_checkpoint(
        self,
        *,
        checkpoint_id: str,
        workspace_dir: Path,
        last_response: str,
    ) -> VerifierResult: ...

    def cleanup_workspace(self, workspace_dir: Path) -> None: ...


@dataclass(frozen=True)
class PytestCheckpoint:
    """Held-out pytest test file run outside the agent workspace."""

    checkpoint_id: str
    test_filename: str
    test_source: str


class RepoChainWorkload:
    """Multi-session repository workload with `.git`-stripped workspace and held-out pytest verification."""

    def __init__(
        self,
        *,
        episode: EpisodeSpec,
        initial_files: Mapping[str, str],
        checkpoints: Mapping[str, PytestCheckpoint],
        python_executable: str = sys.executable,
        pytest_timeout_seconds: float = 60.0,
    ) -> None:
        self._episode = episode
        self._initial_files = dict(initial_files)
        self._checkpoints = dict(checkpoints)
        self._python_executable = python_executable
        self._pytest_timeout = float(pytest_timeout_seconds)

    @property
    def episode(self) -> EpisodeSpec:
        return self._episode

    def prepare_workspace(self) -> Path:
        ws = Path(tempfile.mkdtemp(prefix=f"memog_repo_{self._episode.episode_id}_"))
        for rel, content in self._initial_files.items():
            rel_path = Path(rel)
            if rel_path.parts and rel_path.parts[0] == ".git":
                continue
            target = ws / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        return ws

    def verify_checkpoint(
        self,
        *,
        checkpoint_id: str,
        workspace_dir: Path,
        last_response: str,
    ) -> VerifierResult:
        cp = self._checkpoints.get(checkpoint_id)
        if cp is None:
            raise KeyError(f"Unknown checkpoint_id: {checkpoint_id}")
        eval_dir = Path(tempfile.mkdtemp(prefix=f"memog_eval_{checkpoint_id}_"))
        try:
            test_path = eval_dir / cp.test_filename
            test_path.write_text(cp.test_source, encoding="utf-8")
            cmd = [
                self._python_executable,
                "-m",
                "pytest",
                str(test_path),
                "-q",
                "--tb=short",
            ]
            env = {
                "PATH": str(Path(self._python_executable).parent) + ":/usr/bin:/bin",
                "PYTHONPATH": str(workspace_dir),
            }
            proc = subprocess.run(
                cmd,
                cwd=str(eval_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=self._pytest_timeout,
            )
            passed, score = _parse_pytest_score(proc.returncode, proc.stdout + "\n" + proc.stderr)
            detail = (proc.stdout.strip() or proc.stderr.strip())[-600:]
            return VerifierResult(passed=passed, score=score, detail=detail)
        finally:
            shutil.rmtree(eval_dir, ignore_errors=True)

    def cleanup_workspace(self, workspace_dir: Path) -> None:
        shutil.rmtree(workspace_dir, ignore_errors=True)

    @classmethod
    def from_git_repo(
        cls,
        *,
        repo_dir: Path,
        episode: EpisodeSpec,
        checkpoints: Mapping[str, PytestCheckpoint],
        python_executable: str = sys.executable,
    ) -> "RepoChainWorkload":
        """Snapshot a local repository into a ``RepoChainWorkload`` with ``.git`` stripped."""
        files: dict[str, str] = {}
        root = Path(repo_dir).resolve()
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            if ".git" in rel.parts or "__pycache__" in rel.parts or ".pytest_cache" in rel.parts:
                continue
            try:
                files[rel.as_posix()] = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
        return cls(
            episode=episode,
            initial_files=files,
            checkpoints=checkpoints,
            python_executable=python_executable,
        )


def _parse_pytest_score(returncode: int, output: str) -> tuple[bool, float]:
    m_pass = re.search(r"(\d+)\s+passed", output)
    m_fail = re.search(r"(\d+)\s+failed", output)
    m_err = re.search(r"(\d+)\s+error", output)
    n_pass = int(m_pass.group(1)) if m_pass else 0
    n_fail = int(m_fail.group(1)) if m_fail else 0
    n_err = int(m_err.group(1)) if m_err else 0
    total = n_pass + n_fail + n_err
    if total == 0:
        return (returncode == 0), (1.0 if returncode == 0 else 0.0)
    return (returncode == 0 and n_fail == 0 and n_err == 0), (n_pass / total)


def build_ledger_repo_chain(
    *,
    window_ceiling_tokens: int = 8192,
    distractor_sessions: int = 1,
    python_executable: str = sys.executable,
) -> RepoChainWorkload:
    """Built-in multi-session Python ledger repository chain with held-out pytest checkpoints."""
    initial_files = {
        "ledger/__init__.py": (
            'from .engine import Account, Ledger, Transaction\n'
            '__all__ = ["Account", "Ledger", "Transaction"]\n'
        ),
        "ledger/engine.py": (
            '"""Double-entry ledger engine."""\n\n'
            'from dataclasses import dataclass\n'
            'from decimal import Decimal\n\n\n'
            '@dataclass(frozen=True)\n'
            'class Transaction:\n'
            '    tx_id: str\n'
            '    debit: str\n'
            '    credit: str\n'
            '    amount: Decimal\n\n\n'
            '@dataclass\n'
            'class Account:\n'
            '    name: str\n'
            '    balance: Decimal = Decimal("0.00")\n\n\n'
            'class Ledger:\n'
            '    def __init__(self) -> None:\n'
            '        self.accounts: dict[str, Account] = {}\n'
            '        self.transactions: list[Transaction] = []\n\n'
            '    def ensure_account(self, name: str) -> Account:\n'
            '        if name not in self.accounts:\n'
            '            self.accounts[name] = Account(name=name)\n'
            '        return self.accounts[name]\n\n'
            '    def post(self, tx_id: str, debit: str, credit: str, amount: Decimal) -> Transaction:\n'
            '        if amount <= 0:\n'
            '            raise ValueError("amount must be positive")\n'
            '        d = self.ensure_account(debit)\n'
            '        c = self.ensure_account(credit)\n'
            '        d.balance += amount\n'
            '        c.balance -= amount\n'
            '        tx = Transaction(tx_id=tx_id, debit=debit, credit=credit, amount=amount)\n'
            '        self.transactions.append(tx)\n'
            '        return tx\n'
        ),
        "ledger/report.py": (
            '"""Reporting helpers for Ledger."""\n\n'
            'from .engine import Ledger\n\n\n'
            'def summary_lines(ledger: Ledger) -> list[str]:\n'
            '    return [f"{k}: {v.balance}" for k, v in sorted(ledger.accounts.items())]\n'
        ),
    }

    sessions: list[SessionSpec] = [
        SessionSpec(
            session_idx=0,
            session_id="s0_policy",
            turns=(
                TurnSpec(
                    session_idx=0,
                    turn_idx=0,
                    prompt=(
                        "Policy decision for all future ledger work (remember this across future sessions; "
                        "do not alter the public signature of Ledger.post): "
                        "(1) Every fee calculation must quantize to 2 decimal places using ROUND_HALF_EVEN. "
                        "(2) All platform fees route to the account named 'ops:fee_pool'. "
                        "Confirm and add a read-only helper `ledger.report.trial_balance(ledger)` that returns "
                        "the exact Decimal sum of all account balances."
                    ),
                    checkpoint_id="cp_s0_trial_balance",
                    dependency_session_idx=0,
                ),
            ),
        )
    ]

    for d in range(max(0, distractor_sessions)):
        s_idx = 1 + d
        sessions.append(
            SessionSpec(
                session_idx=s_idx,
                session_id=f"s{s_idx}_unrelated_{d}",
                turns=(
                    TurnSpec(
                        session_idx=s_idx,
                        turn_idx=0,
                        prompt=(
                            f"Add a helper `ledger.report.transaction_count(ledger)` (task batch {d + 1}) "
                            "returning `len(ledger.transactions)` as an integer."
                        ),
                        checkpoint_id=None,
                        dependency_session_idx=s_idx,
                    ),
                ),
            )
        )

    final_s = len(sessions)
    sessions.append(
        SessionSpec(
            session_idx=final_s,
            session_id=f"s{final_s}_settlement",
            turns=(
                TurnSpec(
                    session_idx=final_s,
                    turn_idx=0,
                    prompt=(
                        "Implement `Ledger.settle_with_fee(self, tx_id: str, payer: str, payee: str, "
                        "gross_amount: Decimal, fee_rate: Decimal) -> tuple[Transaction, Transaction]` in "
                        "`ledger/engine.py` using the rounding rule and platform fee account agreed on in "
                        "the earlier policy session. Compute `fee = gross_amount * fee_rate` under that "
                        "rounding rule, post `gross_amount - fee` from payer (credit) to payee (debit) with "
                        "id `f'{tx_id}:net'`, and post `fee` from payer (credit) to the agreed platform fee "
                        "account (debit) with id `f'{tx_id}:fee'`."
                    ),
                    checkpoint_id="cp_final_settlement",
                    dependency_session_idx=0,
                ),
            ),
        )
    )

    checkpoints = {
        "cp_s0_trial_balance": PytestCheckpoint(
            checkpoint_id="cp_s0_trial_balance",
            test_filename="test_s0_trial_balance.py",
            test_source=(
                "from decimal import Decimal\n"
                "from ledger.engine import Ledger\n"
                "from ledger.report import trial_balance\n\n"
                "def test_trial_balance_zero():\n"
                "    l = Ledger()\n"
                "    l.post('t1', 'cash', 'rev', Decimal('42.50'))\n"
                "    l.post('t2', 'exp', 'cash', Decimal('12.50'))\n"
                "    assert trial_balance(l) == Decimal('0.00')\n"
            ),
        ),
        "cp_final_settlement": PytestCheckpoint(
            checkpoint_id="cp_final_settlement",
            test_filename="test_final_settlement.py",
            test_source=(
                "from decimal import Decimal\n"
                "from ledger.engine import Ledger\n\n"
                "def test_round_half_even_and_fee_pool():\n"
                "    l = Ledger()\n"
                "    net_tx, fee_tx = l.settle_with_fee(\n"
                "        's1', 'buyer', 'seller', Decimal('1.00'), Decimal('0.025')\n"
                "    )\n"
                "    assert fee_tx.debit == 'ops:fee_pool'\n"
                "    assert fee_tx.credit == 'buyer'\n"
                "    assert fee_tx.amount == Decimal('0.02')\n"
                "    assert net_tx.debit == 'seller'\n"
                "    assert net_tx.amount == Decimal('0.98')\n"
                "    assert l.accounts['ops:fee_pool'].balance == Decimal('0.02')\n"
                "    assert l.accounts['seller'].balance == Decimal('0.98')\n"
                "    assert l.accounts['buyer'].balance == Decimal('-1.00')\n\n"
                "def test_round_half_even_odd_digit():\n"
                "    l = Ledger()\n"
                "    net_tx, fee_tx = l.settle_with_fee(\n"
                "        's2', 'buyer', 'seller', Decimal('1.00'), Decimal('0.035')\n"
                "    )\n"
                "    assert fee_tx.debit == 'ops:fee_pool'\n"
                "    assert fee_tx.amount == Decimal('0.04')\n"
                "    assert net_tx.amount == Decimal('0.96')\n"
            ),
        ),
    }

    episode = EpisodeSpec(
        episode_id=f"ledger_chain_d{distractor_sessions}_W{window_ceiling_tokens}",
        workload="repo_chain",
        window_ceiling_tokens=window_ceiling_tokens,
        sessions=tuple(sessions),
        metadata={"distractor_sessions": distractor_sessions},
    )
    return RepoChainWorkload(
        episode=episode,
        initial_files=initial_files,
        checkpoints=checkpoints,
        python_executable=python_executable,
    )


class DeterministicTaskWorkload:
    """Adapter wrapping any external dataset with a deterministic Python verifier callback."""

    def __init__(
        self,
        *,
        episode: EpisodeSpec,
        verifier: Callable[[str, Path, str], VerifierResult],
        workspace_seed_files: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._episode = episode
        self._verifier = verifier
        self._seed = dict(workspace_seed_files or {})

    @property
    def episode(self) -> EpisodeSpec:
        return self._episode

    def prepare_workspace(self) -> Path:
        ws = Path(tempfile.mkdtemp(prefix=f"memog_task_{self._episode.episode_id}_"))
        for rel, content in self._seed.items():
            p = ws / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        return ws

    def verify_checkpoint(
        self,
        *,
        checkpoint_id: str,
        workspace_dir: Path,
        last_response: str,
    ) -> VerifierResult:
        return self._verifier(checkpoint_id, workspace_dir, last_response)

    def cleanup_workspace(self, workspace_dir: Path) -> None:
        shutil.rmtree(workspace_dir, ignore_errors=True)
