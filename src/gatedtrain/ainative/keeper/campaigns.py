"""Campaign records under the keeper state directory (design section 5.2): `campaigns/<hex>/campaign.json`,
`rounds/<n>.json` and `records.jsonl`. Files follow the `KeeperState` conventions; the store borrows its private
helpers (mode 0600/0700, temp+rename, `O_APPEND|O_NOFOLLOW`, torn-last-line handling) instead of copying them.
Documents are plain dicts held as the caller gives them; what they contain is decided by the caller."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...errors import Problem, Refused
from .. import signing
from ..campaign_rules import RULE
from .state import _check_sha, _damaged, _hex

if TYPE_CHECKING:
    from .state import KeeperState

SCHEMA_CAMPAIGN = "gatedtrain.ainative.keeper_campaign"
SCHEMA_ROUND = "gatedtrain.ainative.keeper_campaign_round"
SCHEMA_VERSION = 1
_TEMP = re.compile(r"\.campaign\.json\..+\.tmp")        # `_write_atomic`'s temp file of `campaign.json`


def _refuse(field: str, message: str, fix: str) -> Refused:
    return Refused([Problem(RULE, field, message, fix)])


class CampaignStore:
    def __init__(self, state: "KeeperState") -> None:
        self.state = state
        self._by_set: dict[str, str] = {}
        root = state.dir / "campaigns"
        if root.is_dir():
            for path in sorted(root.iterdir()):
                cid = f"sha256:{path.name}"
                doc = self._load(cid)
                if doc is None:
                    self._drop_unfinished(path)
                    continue
                self._index(cid, doc)
                rel = f"{self._rel(cid)}/records.jsonl"
                state._drop_torn_line(rel)
                for env in state._read_records(rel):
                    state._signed.add(signing.envelope_sha256(env))

    @staticmethod
    def _drop_unfinished(path: Path) -> None:
        """A campaign folder without `campaign.json`: an `open` that stopped between making the folder and renaming
        the document into place leaves at most the document's temp file, and is removed; anything else (rounds,
        records, other files, a link) is damage, refused."""
        if path.is_symlink() or not path.is_dir():
            raise _damaged(f"campaigns/{path.name}/campaign.json")
        entries = list(path.iterdir())
        if not all(_TEMP.fullmatch(e.name) and e.is_file() and not e.is_symlink() for e in entries):
            raise _damaged(f"campaigns/{path.name}/campaign.json")
        for e in entries:
            e.unlink()
        path.rmdir()

    @staticmethod
    def _rel(campaign_id: str) -> str:
        return f"campaigns/{_hex(_check_sha(campaign_id, 'campaign'))}"

    def _load(self, campaign_id: str) -> dict | None:
        stored = self.state._read_json(f"{self._rel(campaign_id)}/campaign.json", SCHEMA_CAMPAIGN)
        if stored is None:
            return None
        if not isinstance(stored.get("campaign"), dict):
            raise _damaged(f"{self._rel(campaign_id)}/campaign.json")
        return stored["campaign"]

    def _index(self, campaign_id: str, doc: dict) -> None:
        sealed = doc.get("target_sealed_id")
        if isinstance(sealed, str):
            self._by_set[sealed] = campaign_id

    def open(self, campaign_id: str, doc: dict) -> dict:
        """Store a new campaign; the same id again returns the stored one, another id on the same target set is
        refused (AN-37)."""
        if not isinstance(doc, dict):
            raise _refuse("campaign", "the campaign document is not a JSON object", "send a JSON object")
        with self.state._mutex:
            existing = self._load(campaign_id)
            if existing is not None:
                return existing
            sealed = doc.get("target_sealed_id")
            if isinstance(sealed, str) and sealed in self._by_set:
                raise _refuse("target_sealed_id", "this target set already has a campaign",
                              "use that campaign; one campaign runs per target set")
            self.state._write_json(f"{self._rel(campaign_id)}/campaign.json", {
                "schema": SCHEMA_CAMPAIGN, "schema_version": SCHEMA_VERSION, "campaign_id": campaign_id,
                "campaign": doc})
            self._index(campaign_id, doc)
            return doc

    def get(self, campaign_id: str) -> dict:
        with self.state._mutex:
            doc = self._load(campaign_id)
            if doc is None:
                raise _refuse("campaign", "the keeper has no such campaign", "open the campaign first")
            return doc

    def update(self, campaign_id: str, doc: dict) -> None:
        """Replace the stored campaign document (status, chain head); the target set cannot change."""
        with self.state._mutex:
            if self.get(campaign_id).get("target_sealed_id") != doc.get("target_sealed_id"):
                raise _refuse("target_sealed_id", "a campaign keeps its target set", "open a new campaign instead")
            self.state._write_json(f"{self._rel(campaign_id)}/campaign.json", {
                "schema": SCHEMA_CAMPAIGN, "schema_version": SCHEMA_VERSION, "campaign_id": campaign_id,
                "campaign": doc})

    def _round_rel(self, campaign_id: str, n: int) -> str:
        if not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
            raise _refuse("round", "the round number is not a positive integer", "use 1, 2, 3, ...")
        return f"{self._rel(campaign_id)}/rounds/{n}.json"

    def put_round(self, campaign_id: str, n: int, round_doc: dict) -> None:
        with self.state._mutex:
            self.get(campaign_id)
            self.state._write_json(self._round_rel(campaign_id, n), {
                "schema": SCHEMA_ROUND, "schema_version": SCHEMA_VERSION, "round": round_doc})

    def rounds(self, campaign_id: str) -> list[dict]:
        """The stored rounds in round order."""
        with self.state._mutex:
            self.get(campaign_id)
            folder = self.state.dir / self._rel(campaign_id) / "rounds"
            numbers = sorted(int(p.stem) for p in folder.glob("*.json")
                             if re.fullmatch(r"[1-9][0-9]*", p.stem)) if folder.is_dir() else []
            out: list[dict] = []
            for n in numbers:
                stored = self.state._read_json(self._round_rel(campaign_id, n), SCHEMA_ROUND)
                if stored is None or not isinstance(stored.get("round"), dict):
                    raise _damaged(self._round_rel(campaign_id, n))
                out.append(stored["round"])
            return out

    def append_record(self, campaign_id: str, env: dict) -> None:
        """Append a signed envelope to the campaign's records unless it is already there (in this campaign's
        records: a round result is in its project's records too)."""
        with self.state._mutex:
            self.get(campaign_id)
            digest = signing.envelope_sha256(env)
            if digest not in self.state._signed or \
                    digest not in {signing.envelope_sha256(e) for e in self.records(campaign_id)}:
                self.state._append(f"{self._rel(campaign_id)}/records.jsonl", env)
                self.state._signed.add(digest)

    def records(self, campaign_id: str) -> list[dict]:
        with self.state._mutex:
            self.get(campaign_id)
            return self.state._read_records(f"{self._rel(campaign_id)}/records.jsonl")

    def ids(self) -> list[str]:
        """The ids of the stored campaigns, sorted."""
        with self.state._mutex:
            return sorted(set(self._by_set.values()))

    def by_target_set(self, sealed_id: str) -> str | None:
        with self.state._mutex:
            return self._by_set.get(sealed_id)
