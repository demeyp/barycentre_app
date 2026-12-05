"""Community-recommended bars, stored as a small JSON file.

Two storage back-ends with the same interface:
  * GitHubStore - reads/writes a JSON file in a GitHub repo through the Contents API
                  (used on Streamlit Cloud, configured through st.secrets["github"])
  * LocalStore  - plain file in data/ (used when no GitHub secrets are set, e.g. locally)

The GitHub file should live on a branch the app is NOT deployed from (default
"community-data"), so that a recommendation never triggers a redeploy.
"""

import base64
import json
import math
import re
from datetime import date
from pathlib import Path

import requests

DATA_DIR = Path(__file__).parent / "data"
MAX_BARS = 500  # hard cap on the shared file
MIN_DISTANCE_M = 30  # two bars closer than this (with similar names) are duplicates
NAME_RE = re.compile(r"^[\w][\w '’.&()\-]{1,59}$", re.UNICODE)


class ConflictError(Exception):
    """The file changed between our read and our write."""


class RecommendError(Exception):
    """A user-facing reason why a bar could not be added."""


# ----------------------------------------------------------------- back-ends
class LocalStore:
    def __init__(self, path=None):
        self.path = Path(path or DATA_DIR / "community_bars.json")

    def read(self):
        if not self.path.is_file():
            return [], None
        return json.loads(self.path.read_text(encoding="utf8")), None

    def write(self, bars, sha, message):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(bars, ensure_ascii=False, indent=1), encoding="utf8"
        )


class GitHubStore:
    API = "https://api.github.com"

    def __init__(
        self, token, repo, branch="community-data", path="community_bars.json"
    ):
        self.repo, self.branch, self.path = repo, branch, path
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    @property
    def url(self):
        return f"{self.API}/repos/{self.repo}/contents/{self.path}"

    def read(self):
        r = requests.get(
            self.url, headers=self.headers, params={"ref": self.branch}, timeout=10
        )
        if r.status_code == 404:  # file (or branch) not created yet
            return [], None
        r.raise_for_status()
        j = r.json()
        return json.loads(base64.b64decode(j["content"]).decode("utf8")), j["sha"]

    def write(self, bars, sha, message):
        body = {
            "message": message,
            "content": base64.b64encode(
                json.dumps(bars, ensure_ascii=False, indent=1).encode("utf8")
            ).decode(),
            "branch": self.branch,
        }
        if sha:
            body["sha"] = sha
        r = requests.put(self.url, headers=self.headers, json=body, timeout=10)
        if r.status_code in (409, 422):  # stale sha / concurrent edit
            raise ConflictError
        r.raise_for_status()


def get_store(secrets=None):
    """GitHubStore if st.secrets['github'] is configured, else LocalStore."""
    try:
        gh = dict(secrets["github"]) if secrets is not None else None
    except Exception:  # noqa: BLE001  (no secrets file at all)
        gh = None
    if gh and gh.get("token") and gh.get("repo"):
        return GitHubStore(
            gh["token"],
            gh["repo"],
            gh.get("branch", "community-data"),
            gh.get("path", "community_bars.json"),
        )
    return LocalStore()


# ----------------------------------------------------------------- logic
def _dist_m(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    x = (lo2 - lo1) * math.cos((la1 + la2) / 2)
    return 6371000 * math.hypot(x, la2 - la1)


def clean_name(name):
    name = " ".join(str(name or "").split())
    if name.upper().startswith("IDFM"):  # would be mistaken for a metro stop id
        raise RecommendError("Please choose another bar name.")
    if not NAME_RE.match(name):
        raise RecommendError(
            "Bar name must be 2–60 characters (letters, digits, spaces, - ' . & ( ))."
        )
    return name


def load_bars(store):
    try:
        bars, _ = store.read()
    except Exception:  # noqa: BLE001  - never break the app because GitHub is down
        return {}
    return {b["name"]: (b["lat"], b["lon"]) for b in bars}


def add_bar(store, name, lat, lon, retries=3):
    """Append a bar. Returns the cleaned name. Raises RecommendError with a reason."""
    name = clean_name(name)
    for _ in range(retries):
        try:
            bars, sha = store.read()
        except Exception as e:  # noqa: BLE001
            raise RecommendError(f"Could not reach the community list ({e}).") from e
        if len(bars) >= MAX_BARS:
            raise RecommendError("The community list is full.")
        for b in bars:
            same_name = b["name"].casefold() == name.casefold()
            close = _dist_m((b["lat"], b["lon"]), (lat, lon)) < MIN_DISTANCE_M
            if same_name or (close and b["name"].casefold()[:4] == name.casefold()[:4]):
                raise RecommendError(f"“{name}” is already in the community list.")
        bars.append(
            {
                "name": name,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "added": date.today().isoformat(),
            }
        )
        try:
            store.write(bars, sha, f"Add community bar: {name}")
            return name
        except ConflictError:
            continue  # someone else wrote in between: re-read and retry
        except Exception as e:  # noqa: BLE001
            raise RecommendError(f"Could not save the bar ({e}).") from e
    raise RecommendError("The list is busy right now, please try again.")
