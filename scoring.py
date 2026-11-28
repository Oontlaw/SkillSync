from database import db, ScoreLog, Worker
from datetime import datetime
from sqlalchemy import func
from typing import Dict, Any, Optional, List

# --- Point values ---
POINTS = {
    'task_completed_on_time': 10,
    'task_completed_late': 5,
    'task_missed': -15,
    'anomaly_detected': -10,
    'extra_contribution': 20,
    'community_helpful': 5,
    'community_rule_break': -8,
    'community_moderation_action': 3,
}


def _compute_score(worker_id: int, guild_id: Optional[str] = None) -> float:
    """Compute total score from ScoreLog, optionally filtered by guild."""
    q = db.session.query(func.sum(ScoreLog.change)).filter(ScoreLog.worker_id == worker_id)
    if guild_id:
        q = q.filter(ScoreLog.guild_id == guild_id)
    return q.scalar() or 0.0


def _compute_all_scores(guild_id: Optional[str] = None) -> Dict[int, float]:
    """Return dict of {worker_id: score} from ScoreLog."""
    q = db.session.query(ScoreLog.worker_id, func.sum(ScoreLog.change).label('total'))
    if guild_id:
        q = q.filter(ScoreLog.guild_id == guild_id)
    return {r.worker_id: float(r.total) for r in q.group_by(ScoreLog.worker_id).all()}


def award_points(
    worker_id: int,
    reason_key: str,
    source: str = 'system',
    custom_points: Optional[float] = None,
    note: Optional[str] = None
) -> Dict[str, Any]:
    """
    Award or deduct points from a worker.
    
    Args:
        worker_id: ID of the worker to award points to
        reason_key: key from POINTS dict
        source: Source of the points (e.g., 'system', 'discord')
        custom_points: override the default points value from POINTS
        note: Custom note for the reason instead of using reason_key
    
    Returns:
        Dict with worker name, points change, new score, and reason
    """
    worker = db.session.get(Worker, worker_id)
    if not worker:
        return {'error': 'Worker not found'}

    points = custom_points if custom_points is not None else POINTS.get(reason_key, 0)
    reason_text = note or reason_key.replace('_', ' ').title()

    log = ScoreLog(
        worker_id=worker_id,
        change=points,
        reason=reason_text,
        source=source,
        admin_correction=False
    )
    db.session.add(log)
    db.session.flush()
    new_total = _compute_score(worker_id)
    worker.score = new_total
    db.session.commit()

    return {
        'worker': worker.name,
        'change': points,
        'new_score': new_total,
        'reason': reason_text
    }


def correct_case(
    case_id: int,
    new_change: float,
    reason: str,
    admin_name: str
) -> Dict[str, Any]:
    """
    Admin corrects a specific ScoreLog entry (case) by its ID.
    Updates the case's change value directly and records the correction.
    The total score is always SUM(ScoreLog.change) per guild — no arbitrary additions.
    
    Args:
        case_id: ID of the ScoreLog entry to correct
        new_change: New points change value for the entry
        reason: Reason for the correction
        admin_name: Name of the admin making the correction
    
    Returns:
        Dict with worker name, case ID, original and new values, new score, and corrector
    """
    from database import AdminCorrection

    log = db.session.get(ScoreLog, case_id)
    if not log:
        return {'error': f'ScoreLog case {case_id} not found'}

    worker = db.session.get(Worker, log.worker_id)
    original = log.change
    log.change = new_change
    log.admin_correction = True

    correction = AdminCorrection(
        worker_id=log.worker_id,
        original_score_change=original,
        corrected_score_change=new_change,
        reason=reason,
        corrected_by=admin_name
    )
    db.session.add(correction)
    db.session.flush()
    new_total = _compute_score(log.worker_id)
    if worker:
        worker.score = new_total
    db.session.commit()

    return {
        'worker': worker.name if worker else 'Unknown',
        'case_id': case_id,
        'original': original,
        'new_change': new_change,
        'new_score': new_total,
        'corrected_by': admin_name
    }


def get_leaderboard(limit: int = 10, guild_id: Optional[str] = None) -> List[Worker]:
    """Return top workers by score computed from ScoreLog."""
    scores = _compute_all_scores(guild_id=guild_id)
    sorted_workers = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:limit]
    result = []
    for wid, total in sorted_workers:
        w = db.session.get(Worker, wid)
        if w:
            w.score = total  # set computed on the fly
            result.append(w)
    return result


def get_worker_history(worker_id: int) -> List[ScoreLog]:
    """Return full score log for a worker."""
    return ScoreLog.query.filter_by(worker_id=worker_id).order_by(ScoreLog.created_at.desc()).all()
