import { Link } from "react-router";

export function Footer() {
  const year = new Date().getUTCFullYear();
  return (
    <footer className="site-footer">
      <div className="wrap">
        <p className="ft-big" aria-hidden>
          ASTRA
        </p>
        <div className="ft-cols">
          <div>
            <h2>[ USE ]</h2>
            <ul>
              <li>
                <Link to="/studio">Studio</Link>
              </li>
              <li>
                <Link to="/demo">Demo scenes</Link>
              </li>
            </ul>
          </div>
          <div>
            <h2>[ EVIDENCE ]</h2>
            <ul>
              <li>
                <Link to="/results">Results</Link>
              </li>
              <li>
                <Link to="/methods">Methods</Link>
              </li>
              <li>
                <Link to="/about">Data and credits</Link>
              </li>
            </ul>
          </div>
          <div>
            <h2>[ DATA ]</h2>
            <ul className="muted">
              <li>NOAA GOES-16 ABI</li>
              <li>Band 13, 10.35 µm</li>
              <li>Kelvin, 170-340 K</li>
            </ul>
          </div>
          <div>
            <h2>[ LEGAL ]</h2>
            <ul>
              <li>
                <Link to="/privacy">Privacy Policy</Link>
              </li>
              <li>
                <Link to="/terms">Terms and Conditions</Link>
              </li>
            </ul>
          </div>
        </div>
        <div className="ft-base hud">
          <span>ASTRA, Atmospheric State Temporal Reconstruction, {year}</span>
          <span>University project, Engineering Design and Innovation</span>
        </div>
      </div>
    </footer>
  );
}
