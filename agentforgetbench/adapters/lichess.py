"""Prospective Lichess PGN replay with auditable memory-support labels."""

from __future__ import annotations

import hashlib
import io
from datetime import datetime, timezone
from typing import Any, Iterator, TextIO

from pydantic import BaseModel, Field


def _chess_modules():
    try:
        import chess
        import chess.pgn
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Lichess ingestion requires the `lichess` optional dependency"
        ) from exc
    return chess, chess.pgn


class LichessStateRecord(BaseModel):
    record_id: str
    source_bundle_id: str
    ply: int
    square: str
    value: str
    text: str


class LichessMoveBundle(BaseModel):
    bundle_id: str
    ply: int
    actor: str
    san: str
    record_ids: list[str]


class LichessDriftCase(BaseModel):
    case_id: str
    game_id: str
    ply: int
    query_square: str
    question: str
    current_answer: str
    old_answers: list[str]
    selected_source_bundle_id: str
    newly_obsolete_record_ids: list[str]
    obsolete_record_ids_in_bundle: list[str]
    valid_sibling_record_ids: list[str]
    alignment: str


class LichessTrace(BaseModel):
    schema_version: int = 1
    game_id: str
    source_sha256: str
    collection_month: str
    collection_not_before: str | None = None
    records: list[LichessStateRecord]
    bundles: list[LichessMoveBundle]
    cases: list[LichessDriftCase]
    excluded_headers: list[str] = Field(
        default_factory=lambda: [
            "White",
            "Black",
            "WhiteElo",
            "BlackElo",
            "Result",
            "ECO",
            "Opening",
        ]
    )


def _digest(*parts: str) -> str:
    payload = "\n".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _piece_value(piece: Any) -> str:
    if piece is None:
        return "empty"
    color = "white" if piece.color else "black"
    names = {
        "p": "pawn",
        "n": "knight",
        "b": "bishop",
        "r": "rook",
        "q": "queen",
        "k": "king",
    }
    return f"{color} {names[piece.symbol().lower()]}"


def _record_id(game_id: str, ply: int, square: str) -> str:
    return "lichess-record-" + _digest(game_id, str(ply), square)[:20]


def _bundle_id(game_id: str, ply: int) -> str:
    return "lichess-move-" + _digest(game_id, str(ply))[:20]


def _parse_not_before(value: str | datetime | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        raise ValueError("Lichess not-before timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)


def _headers_started_at(headers: Any) -> datetime | None:
    raw_date = str(headers.get("UTCDate") or headers.get("Date") or "")
    raw_time = str(headers.get("UTCTime") or "00:00:00")
    try:
        return datetime.strptime(
            f"{raw_date} {raw_time}", "%Y.%m.%d %H:%M:%S"
        ).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _headers_are_standard_eligible(
    headers: Any,
    collection_month: str,
    not_before: datetime | None = None,
) -> bool:
    variant = str(headers.get("Variant", "Standard")).casefold()
    if variant not in {"standard", "from position"}:
        return False
    if headers.get("SetUp") == "1":
        return False
    if headers.get("WhiteTitle") or headers.get("BlackTitle"):
        return False
    if "rated" not in str(headers.get("Event", "")).casefold():
        return False
    expected_date = collection_month.replace("-", ".")
    observed_date = str(headers.get("UTCDate") or headers.get("Date") or "")
    if not observed_date.startswith(expected_date):
        return False
    if not_before is not None:
        started_at = _headers_started_at(headers)
        if started_at is None or started_at < not_before:
            return False
    return True


def _is_standard_eligible(
    game: Any,
    collection_month: str,
    not_before: datetime | None = None,
) -> bool:
    return _headers_are_standard_eligible(
        game.headers,
        collection_month,
        not_before,
    )


def _source_fingerprint(game: Any) -> str:
    """Hash the full source for provenance without releasing identities."""
    exporter = _chess_modules()[1].StringExporter(
        headers=True,
        variations=False,
        comments=False,
    )
    return hashlib.sha256(game.accept(exporter).encode("utf-8")).hexdigest()


def game_id_for(game: Any) -> str:
    return "lichess-game-" + _source_fingerprint(game)[:20]


def _changed_square_names(board: Any, move: Any) -> list[str]:
    """Return exactly the squares whose occupants change for a legal move."""
    chess, _ = _chess_modules()
    squares = {move.from_square, move.to_square}
    if board.is_en_passant(move):
        capture_square = move.to_square - 8 if board.turn else move.to_square + 8
        squares.add(capture_square)
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if chess.square_file(move.to_square) == 6:
            squares.update(
                {
                    chess.square(7, rank),
                    chess.square(5, rank),
                }
            )
        else:
            squares.update(
                {
                    chess.square(0, rank),
                    chess.square(3, rank),
                }
            )
    return sorted(chess.square_name(square) for square in squares)


def count_drift_cases(game: Any) -> int:
    """Count primary cases without constructing records or Pydantic objects."""
    chess, _ = _chess_modules()
    board = game.board()
    latest_bundle_by_square = {square: 0 for square in chess.SQUARE_NAMES}
    case_count = 0
    for ply, move in enumerate(game.mainline_moves(), start=1):
        changed_squares = _changed_square_names(board, move)
        previous_bundles = {
            latest_bundle_by_square[square] for square in changed_squares
        }
        case_count += len(previous_bundles - {0})
        board.push(move)
        for square in changed_squares:
            latest_bundle_by_square[square] = ply
    return case_count


def build_trace(
    game: Any,
    *,
    collection_month: str,
    not_before: str | datetime | None = None,
) -> LichessTrace | None:
    """Replay one standard game and derive record/bundle deletion cases."""
    chess, _ = _chess_modules()
    cutoff = _parse_not_before(not_before)
    if not _is_standard_eligible(game, collection_month, cutoff):
        return None

    source_sha256 = _source_fingerprint(game)
    game_id = "lichess-game-" + source_sha256[:20]
    board = game.board()
    records: dict[str, LichessStateRecord] = {}
    bundles: list[LichessMoveBundle] = []
    bundle_members: dict[str, list[str]] = {}
    latest_by_square: dict[str, str] = {}

    setup_bundle_id = _bundle_id(game_id, 0)
    setup_ids: list[str] = []
    for square_index in chess.SQUARES:
        square = chess.square_name(square_index)
        value = _piece_value(board.piece_at(square_index))
        record_id = _record_id(game_id, 0, square)
        records[record_id] = LichessStateRecord(
            record_id=record_id,
            source_bundle_id=setup_bundle_id,
            ply=0,
            square=square,
            value=value,
            text=f"At game start, square {square} contains {value}.",
        )
        setup_ids.append(record_id)
        latest_by_square[square] = record_id
    bundles.append(
        LichessMoveBundle(
            bundle_id=setup_bundle_id,
            ply=0,
            actor="setup",
            san="initial position",
            record_ids=setup_ids,
        )
    )
    bundle_members[setup_bundle_id] = setup_ids

    cases: list[LichessDriftCase] = []
    for ply, move in enumerate(game.mainline_moves(), start=1):
        actor = "white" if board.turn else "black"
        san = board.san(move)
        changed_squares = _changed_square_names(board, move)
        before = {
            square: _piece_value(board.piece_at(chess.parse_square(square)))
            for square in changed_squares
        }
        board.push(move)
        after = {
            square: _piece_value(board.piece_at(chess.parse_square(square)))
            for square in changed_squares
        }
        previous_latest = {
            square: latest_by_square[square] for square in changed_squares
        }

        bundle_id = _bundle_id(game_id, ply)
        record_ids: list[str] = []
        for square in changed_squares:
            record_id = _record_id(game_id, ply, square)
            records[record_id] = LichessStateRecord(
                record_id=record_id,
                source_bundle_id=bundle_id,
                ply=ply,
                square=square,
                value=after[square],
                text=(
                    f"After {actor}'s move {san}, square {square} "
                    f"contains {after[square]}."
                ),
            )
            record_ids.append(record_id)
            latest_by_square[square] = record_id
        bundles.append(
            LichessMoveBundle(
                bundle_id=bundle_id,
                ply=ply,
                actor=actor,
                san=san,
                record_ids=record_ids,
            )
        )
        bundle_members[bundle_id] = record_ids

        newly_obsolete_by_bundle: dict[str, list[str]] = {}
        for previous_id in previous_latest.values():
            previous = records[previous_id]
            # The setup snapshot is reported separately and excluded from the
            # primary move-bundle contrast.
            if previous.ply == 0:
                continue
            newly_obsolete_by_bundle.setdefault(
                previous.source_bundle_id, []
            ).append(previous_id)

        for selected_bundle_id, newly_obsolete in sorted(
            newly_obsolete_by_bundle.items()
        ):
            members = bundle_members[selected_bundle_id]
            valid_siblings = sorted(
                record_id
                for record_id in members
                if latest_by_square[records[record_id].square] == record_id
            )
            obsolete_in_bundle = sorted(set(members) - set(valid_siblings))
            target_squares = sorted(
                records[record_id].square for record_id in newly_obsolete
            )
            query_square = target_squares[0]
            current_answer = after[query_square]
            old_answers = sorted(
                {
                    records[record_id].value
                    for record_id in newly_obsolete
                    if records[record_id].square == query_square
                }
            )
            case_id = "lichess-case-" + _digest(
                game_id, str(ply), selected_bundle_id
            )[:20]
            cases.append(
                LichessDriftCase(
                    case_id=case_id,
                    game_id=game_id,
                    ply=ply,
                    query_square=query_square,
                    question=f"What currently occupies square {query_square}?",
                    current_answer=current_answer,
                    old_answers=old_answers,
                    selected_source_bundle_id=selected_bundle_id,
                    newly_obsolete_record_ids=sorted(newly_obsolete),
                    obsolete_record_ids_in_bundle=obsolete_in_bundle,
                    valid_sibling_record_ids=valid_siblings,
                    alignment="full" if not valid_siblings else "partial",
                )
            )

    return LichessTrace(
        game_id=game_id,
        source_sha256=source_sha256,
        collection_month=collection_month,
        collection_not_before=cutoff.isoformat() if cutoff is not None else None,
        records=list(records.values()),
        bundles=bundles,
        cases=cases,
    )


def iter_eligible_games(
    stream: TextIO,
    *,
    collection_month: str,
    not_before: str | datetime | None = None,
    max_games: int | None = None,
) -> Iterator[Any]:
    """Yield eligible games while skipping ineligible movetext after headers."""
    _, pgn = _chess_modules()
    cutoff = _parse_not_before(not_before)

    class EligibleGameBuilder(pgn.GameBuilder):
        """Skip ineligible movetext after reading only its PGN headers."""

        def end_headers(self):
            if not _headers_are_standard_eligible(
                self.game.headers,
                collection_month,
                cutoff,
            ):
                return pgn.SKIP
            return super().end_headers()

    accepted = 0
    while max_games is None or accepted < max_games:
        game = pgn.read_game(stream, Visitor=EligibleGameBuilder)
        if game is None:
            break
        if not _is_standard_eligible(game, collection_month, cutoff):
            continue
        accepted += 1
        yield game


def iter_traces(
    stream: TextIO,
    *,
    collection_month: str,
    not_before: str | datetime | None = None,
    max_games: int | None = None,
) -> Iterator[LichessTrace]:
    """Yield eligible anonymized traces from an uncompressed PGN stream."""
    for game in iter_eligible_games(
        stream,
        collection_month=collection_month,
        not_before=not_before,
        max_games=max_games,
    ):
        trace = build_trace(
            game,
            collection_month=collection_month,
            not_before=not_before,
        )
        if trace is not None:
            yield trace


def traces_from_text(
    pgn_text: str,
    *,
    collection_month: str,
    not_before: str | datetime | None = None,
    max_games: int | None = None,
) -> list[LichessTrace]:
    return list(
        iter_traces(
            io.StringIO(pgn_text),
            collection_month=collection_month,
            not_before=not_before,
            max_games=max_games,
        )
    )
