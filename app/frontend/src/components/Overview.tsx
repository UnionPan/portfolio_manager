import Frontier from "./Frontier";
import Holdings from "./Holdings";
import Risk from "./Risk";

/** The integrated workspace: chart left, risk metrics right, holdings below. */
export default function Overview() {
  return (
    <div className="panel-grid">
      <div><Frontier /></div>
      <div><Risk /></div>
      <div className="span-2"><Holdings /></div>
    </div>
  );
}
