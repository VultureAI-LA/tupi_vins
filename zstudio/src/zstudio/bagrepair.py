"""Reopening a ROS 2 bag whose recording never closed.

rosbag2 writes ``metadata.yaml`` only when a recording closes, so a recorder that crashed or was
killed leaves its ``.db3`` without it and readers refuse the bag, although the messages it had
committed are intact (zstudio's recorder commits every few seconds). ``repair_bag`` rebuilds
the metadata from the database's own topics and messages tables, as ``ros2 bag reindex`` does.

Opening the database rolls back its last, unfinished transaction: the seconds since the
recorder's last commit. A recording by a zstudio that committed only when recording stopped is
one transaction from start to end, and rolling it back would erase it; such a bag is refused
and left untouched.
"""

import json
import sqlite3
import struct
from pathlib import Path

METADATA = "metadata.yaml"
_JOURNAL_MAGIC = bytes.fromhex("d9d505f920a163d7")  # SQLite rollback journal header
_KEEP_SMALL = 64 << 20  # a rollback this small is always allowed: the last seconds of a recording


def uncommitted_bytes(db):
    """Bytes of ``db`` that rolling back its hot journal would discard (0 when it has none)."""
    db = Path(db)
    journal = db.with_name(db.name + "-journal")
    try:
        with journal.open("rb") as f:
            head = f.read(28)
    except OSError:
        return 0
    if len(head) < 28 or head[:8] != _JOURNAL_MAGIC:
        return 0  # no journal, or one already finalized (zeroed header)
    initial_pages = struct.unpack(">I", head[16:20])[0]
    page_size = struct.unpack(">I", head[24:28])[0]
    return max(0, db.stat().st_size - initial_pages * page_size)


def needs_repair(path):
    """A bag directory holding one SQLite file and no metadata: a recording that never closed."""
    path = Path(path)
    return path.is_dir() and not (path / METADATA).exists() and len(list(path.glob("*.db3"))) == 1


def _quote(text):
    return json.dumps(str(text))  # a JSON string is a valid YAML scalar


def repair_bag(path):
    """Write ``metadata.yaml`` for the bag directory ``path`` from its database; its path."""
    path = Path(path)
    if not needs_repair(path):
        raise ValueError(f"{path} is not a bag directory missing its metadata")
    (db,) = path.glob("*.db3")
    pending, size = uncommitted_bytes(db), db.stat().st_size
    if pending > _KEEP_SMALL and pending > size / 2:
        from .logs import LogError

        raise LogError(
            f"{path.name} was not closed, and {pending / 1e9:.1f} GB of it ({pending / size:.0%}) was never "
            "committed: it was recorded by a zstudio that committed only when recording stopped. Opening "
            "it would roll that back and erase the recording, so it is left untouched."
        )
    con = sqlite3.connect(db)  # the last, unfinished transaction is rolled back here
    try:
        columns = {row[1] for row in con.execute("PRAGMA table_info(topics)")}
        hash_column = "type_description_hash" if "type_description_hash" in columns else "''"
        topics = con.execute(f"SELECT id, name, type, serialization_format, {hash_column} FROM topics ORDER BY id").fetchall()
        stats = {
            row[0]: row[1:]
            for row in con.execute("SELECT topic_id, COUNT(*), MIN(timestamp), MAX(timestamp) FROM messages GROUP BY topic_id")
        }
    finally:
        con.close()
    counted = [s for s in stats.values() if s[0]]
    total = sum(s[0] for s in counted)
    start = min((s[1] for s in counted), default=0)
    duration = max((s[2] for s in counted), default=0) - start
    lines = [
        "rosbag2_bagfile_information:",
        "  compression_format: ''",
        "  compression_mode: ''",
        "  custom_data: null",
        "  duration:",
        f"    nanoseconds: {duration}",
        "  files:",
        "  - duration:",
        f"      nanoseconds: {duration}",
        f"    message_count: {total}",
        f"    path: {_quote(db.name)}",
        "    starting_time:",
        f"      nanoseconds_since_epoch: {start}",
        f"  message_count: {total}",
        "  relative_file_paths:",
        f"  - {_quote(db.name)}",
        "  ros_distro: rosbags",
        "  starting_time:",
        f"    nanoseconds_since_epoch: {start}",
        "  storage_identifier: sqlite3",
        "  topics_with_message_count:",
    ]
    for topic_id, name, msgtype, serialization, type_hash in topics:
        lines += [
            f"  - message_count: {stats.get(topic_id, (0,))[0]}",
            "    topic_metadata:",
            f"      name: {_quote(name)}",
            "      offered_qos_profiles: []",
            f"      serialization_format: {_quote(serialization or 'cdr')}",
            f"      type: {_quote(msgtype)}",
            f"      type_description_hash: {_quote(type_hash or '')}",
        ]
    lines.append("  version: 9")
    out = path / METADATA
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
