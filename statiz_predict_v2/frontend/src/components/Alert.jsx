export default function Alert({ type = "info", message, onClose }) {
  if (!message) return null;
  return (
    <div className={`alert alert-${type}`} role="alert">
      <span>{message}</span>
      {onClose ? (
        <button type="button" className="icon-button small" onClick={onClose} aria-label="알림 닫기">
          x
        </button>
      ) : null}
    </div>
  );
}
