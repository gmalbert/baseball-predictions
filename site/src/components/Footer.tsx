/**
 * Betting Oracle footer — parity with footer.py FOOTER_HTML.
 */
export default function Footer() {
  return (
    <footer className="site-footer">
      <p>
        Powered by <a href="https://www.betting-oracle.com" target="_blank" rel="noreferrer">Betting Oracle</a>
      </p>
      <p className="small">
        Sports Prediction Analytics
        <br />
        All content is for informational purposes only and does not constitute betting advice. Wager responsibly.
      </p>
      <a href="https://www.betting-oracle.com" target="_blank" rel="noreferrer">
        <img
          src="https://raw.githubusercontent.com/gmalbert/betting-oracle/main/data_files/logo.png"
          alt="Betting Oracle Logo"
        />
      </a>
    </footer>
  )
}
