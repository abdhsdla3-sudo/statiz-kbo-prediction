export default function SummaryCards({ summary, submissionStatus }) {
  const cards = [
    { label: "총 경기 수", value: summary?.total_games ?? 0 },
    { label: "홈 승 예측 비율", value: `${summary?.home_pick_ratio ?? 0}%` },
    { label: "평균 홈 승률", value: `${summary?.average_home_win_pct ?? 0}%` },
    {
      label: "API 제출 상태",
      value: submissionStatus?.label || "미제출",
      detail:
        (submissionStatus?.total_games ?? 0) > 0
          ? `${submissionStatus?.submitted_games ?? 0}/${submissionStatus?.total_games ?? 0} 경기`
          : "제출 로그 없음",
    },
  ];

  return (
    <div className="summary-grid">
      {cards.map((card) => (
        <div className={`summary-card ${card.label === "API 제출 상태" ? `submission-summary ${submissionStatus?.state || "not_submitted"}` : ""}`} key={card.label}>
          <span>{card.label}</span>
          <strong>{card.value}</strong>
          {card.detail ? <small>{card.detail}</small> : null}
        </div>
      ))}
    </div>
  );
}
