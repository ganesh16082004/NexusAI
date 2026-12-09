from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from pydantic import BaseModel

from app.db.session import get_db
from app.evals.eval_service import run_evaluation

router = APIRouter(prefix="/evals", tags=["evaluation"])


class EvalRunResponse(BaseModel):
    status: str
    metrics: dict


@router.post("/run", response_model=EvalRunResponse)
async def run_evals(
    db: Session = Depends(get_db),
    name: str = "baseline",
):
    metrics = await run_evaluation(db, name=name)
    return EvalRunResponse(status="completed", metrics=metrics)
