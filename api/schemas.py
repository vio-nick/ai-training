"""原有评分接口与文件分析共用的输入校验。"""

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    participant_id: str | None = Field(
        default=None, max_length=80, description="可选记录编号"
    )
    step_speed_m_s: float = Field(ge=0, description="步速 (m/s)")
    cadence_strides_per_min: float = Field(
        ge=0, description="步频 (strides/min，跨步/分钟，不是 steps/min)"
    )
    stride_length_m: float = Field(ge=0, description="跨步长 (m)")
    double_support_pct: float = Field(ge=0, le=100, description="双支撑相（近似） (%)")
    swing_to_stance_ratio: float = Field(ge=0, description="摆动/支撑相比值，无量纲")
    stride_time_cv_pct: float = Field(ge=0, description="跨步时间变异系数 (%)")
