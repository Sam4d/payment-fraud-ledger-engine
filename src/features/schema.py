from __future__ import annotations
import numpy as np

MCC_MAP: dict[str, int] = {
    "5411": 1, "5812": 2, "5541": 3, "5311": 4, "4111": 5,
    "5912": 6, "5732": 7, "5816": 8, "6051": 9, "7995": 10,
    "4829": 11, "5967": 12, "5944": 13,
}

COUNTRY_MAP: dict[str, int] = {
    "US": 1, "CA": 2, "GB": 3, "MX": 4, "DE": 5,
    "BR": 6, "RO": 7, "NG": 8, "RU": 9, "CN": 10,
}

FEATURE_COLUMNS: list[str] = [
    "amount_cents", "log_amount", "card_present", "mcc_code",
    "country_code_id", "hour_of_day",
    "card_cnt_1m", "card_sum_1m", "card_cnt_1h", "card_sum_1h",
    "card_cnt_24h", "card_sum_24h", "card_uniq_merch_24h",
    "merch_cnt_1m", "merch_sum_1m", "merch_cnt_1h", "merch_sum_1h",
    "merch_cnt_24h", "merch_sum_24h", "merch_uniq_card_24h",
    "amt_to_card_avg_24h", "card_vel_ratio_1m_1h",
]

def build_feature_vector(
    amount_cents: int, card_present: bool, mcc: str, country_code: str,
    event_ts_ms: int, card_vel: tuple[int, ...], merch_vel: tuple[int, ...],
) -> np.ndarray:
    c_cnt_1m, c_sum_1m, c_cnt_1h, c_sum_1h, c_cnt_24h, c_sum_24h, c_uniq_24h = card_vel
    m_cnt_1m, m_sum_1m, m_cnt_1h, m_sum_1h, m_cnt_24h, m_sum_24h, m_uniq_24h = merch_vel
    card_avg_24h = (c_sum_24h / c_cnt_24h) if c_cnt_24h > 0 else 0.0
    amt_to_card_avg_24h = amount_cents / (card_avg_24h + 100.0)
    card_vel_ratio_1m_1h = c_cnt_1m / (c_cnt_1h + 1.0)
    hour_of_day = (event_ts_ms // 3_600_000) % 24
    return np.array([
        float(amount_cents), float(np.log1p(amount_cents)),
        1.0 if card_present else 0.0, float(MCC_MAP.get(mcc, 0)),
        float(COUNTRY_MAP.get(country_code, 0)), float(hour_of_day),
        float(c_cnt_1m), float(c_sum_1m), float(c_cnt_1h), float(c_sum_1h),
        float(c_cnt_24h), float(c_sum_24h), float(c_uniq_24h),
        float(m_cnt_1m), float(m_sum_1m), float(m_cnt_1h), float(m_sum_1h),
        float(m_cnt_24h), float(m_sum_24h), float(m_uniq_24h),
        float(amt_to_card_avg_24h), float(card_vel_ratio_1m_1h),
    ], dtype=np.float64)
