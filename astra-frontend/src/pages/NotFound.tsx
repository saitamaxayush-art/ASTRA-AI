import { Link } from "react-router";

export default function NotFound() {
  return (
    <div className="page wrap" style={{ display: "grid", placeItems: "center", textAlign: "center" }}>
      <div>
        <h1 className="display h1">No scan at this address</h1>
        <p className="lede" style={{ margin: "1rem auto 2rem" }}>
          The page you asked for does not exist. Nothing was reconstructed in its place.
        </p>
        <div className="row" style={{ justifyContent: "center" }}>
          <Link to="/" className="btn">
            Back to the story
          </Link>
          <Link to="/studio" className="btn ghost">
            Open the Studio
          </Link>
        </div>
      </div>
    </div>
  );
}
