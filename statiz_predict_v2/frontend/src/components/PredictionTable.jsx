import { useMemo, useState } from "react";

const columns = [
  { key: "s_no", label: "경기번호", numeric: true },
  { key: "game_date", label: "날짜" },
  { key: "matchup", label: "홈/원정" },
  { key: "pitchers", label: "선발투수" },
  { key: "home_win_pct", label: "홈 승리확률 (%)", numeric: true },
  { key: "predicted_team", label: "예측 승리팀" },
  { key: "flow", label: "최근 흐름" },
  { key: "submission_label", label: "API 제출" },
  { key: "lineup", label: "라인업 상태" },
  { key: "bullpen_availability", label: "불펜 제외" },
];

function pctClass(value) {
  const num = Number(value);
  if (Number.isNaN(num)) return "";
  if (num >= 57) return "prob high";
  if (num <= 43) return "prob low";
  return "prob neutral";
}

function formatPct(value) {
  if (value === null || value === undefined || value === "") return "-";
  const num = Number(value);
  return Number.isNaN(num) ? "-" : `${Math.round(num * 100)}%`;
}

function formatLosses(value) {
  if (value === null || value === undefined || value === "") return "-";
  const num = Number(value);
  return Number.isNaN(num) ? "-" : `${Math.round(num)}패`;
}

function estimateWinsFromPct(losses, winPct) {
  if (losses === null || losses === undefined || losses === "") return null;
  if (winPct === null || winPct === undefined || winPct === "") return null;
  const lossCount = Number(losses);
  const pct = Number(winPct);
  if (Number.isNaN(lossCount) || Number.isNaN(pct) || pct >= 1) return null;
  const games = Math.round(lossCount / Math.max(1 - pct, 0.001));
  return Math.max(games - Math.round(lossCount), 0);
}

function formatRecord(wins, losses, winPct) {
  const winSource = wins ?? estimateWinsFromPct(losses, winPct);
  if (winSource === null || winSource === undefined || winSource === "" || losses === null || losses === undefined || losses === "") {
    return "-";
  }
  const winCount = Number(winSource);
  const lossCount = Number(losses);
  if (Number.isNaN(winCount) || Number.isNaN(lossCount)) return "-";
  return `${Math.round(winCount)}승 ${Math.round(lossCount)}패`;
}

function formatStreak(value) {
  if (value === null || value === undefined || value === "") return "-";
  const num = Number(value);
  return Number.isNaN(num) || num <= 0 ? "L0" : `L${Math.round(num)}`;
}

export default function PredictionTable({ rows }) {
  const [sort, setSort] = useState({ key: "s_no", direction: "asc" });

  const displayRows = useMemo(() => {
    const mapped = rows.map((row) => ({
      ...row,
      matchup: `${row.away_team} @ ${row.home_team}`,
      pitchers: `${row.away_sp || "-"} / ${row.home_sp || "-"}`,
      lineup: `원정: ${row.away_lineup_status || "-"} / 홈: ${row.home_lineup_status || "-"}`,
      bullpen_availability: row.bullpen_availability || "-",
      flow: `${formatStreak(row.away_current_loss_streak)} · ${formatRecord(row.away_win_count_last14d, row.away_loss_count_last14d, row.away_win_pct_last14d)} | ${formatStreak(row.home_current_loss_streak)} · ${formatRecord(row.home_win_count_last14d, row.home_loss_count_last14d, row.home_win_pct_last14d)}`,
    }));
    const col = columns.find((item) => item.key === sort.key);
    return [...mapped].sort((a, b) => {
      const av = a[sort.key];
      const bv = b[sort.key];
      if (col?.numeric) {
        return (Number(av) - Number(bv)) * (sort.direction === "asc" ? 1 : -1);
      }
      return String(av ?? "").localeCompare(String(bv ?? ""), "ko") * (sort.direction === "asc" ? 1 : -1);
    });
  }, [rows, sort]);

  function toggleSort(key) {
    setSort((prev) => ({
      key,
      direction: prev.key === key && prev.direction === "asc" ? "desc" : "asc",
    }));
  }

  if (!rows.length) {
    return (
      <section className="panel table-panel">
        <h2>예측 결과</h2>
        <div className="empty-state">예측 결과가 아직 없습니다.</div>
      </section>
    );
  }

  return (
    <section className="panel table-panel">
      <div className="panel-heading compact">
        <div>
          <h2>예측 결과</h2>
          <p>CSV 결과를 경기번호 순서로 불러왔습니다.</p>
        </div>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              {columns.map((column) => (
                <th key={column.key}>
                  <button type="button" onClick={() => toggleSort(column.key)}>
                    {column.label}
                    {sort.key === column.key ? <span>{sort.direction === "asc" ? " ▲" : " ▼"}</span> : null}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {displayRows.map((row) => (
              <tr key={row.s_no}>
                <td>{row.s_no}</td>
                <td>{row.game_date}</td>
                <td>
                  <span className={row.pick === "away" ? "winner" : ""}>{row.away_team}</span>
                  <span className="muted"> @ </span>
                  <span className={row.pick === "home" ? "winner" : ""}>{row.home_team}</span>
                </td>
                <td>{row.pitchers}</td>
                <td>
                  <span className={pctClass(row.home_win_pct)}>{Number(row.home_win_pct).toFixed(2)}</span>
                </td>
                <td>
                  <span className="winner-chip">{row.predicted_team}</span>
                </td>
                <td>
                  <div className="flow-cell">
                    <span>
                      {row.away_team}: {formatStreak(row.away_current_loss_streak)}
                    </span>
                    <small>
                      최근 14일 {formatRecord(row.away_win_count_last14d, row.away_loss_count_last14d, row.away_win_pct_last14d)}
                    </small>
                    <span>
                      {row.home_team}: {formatStreak(row.home_current_loss_streak)}
                    </span>
                    <small>
                      최근 14일 {formatRecord(row.home_win_count_last14d, row.home_loss_count_last14d, row.home_win_pct_last14d)}
                    </small>
                  </div>
                </td>
                <td>
                  <span className={`submission-badge ${row.submission_state || "not_submitted"}`}>
                    {row.submission_label || "미제출"}
                  </span>
                </td>
                <td>{row.lineup}</td>
                <td>{row.bullpen_availability}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
