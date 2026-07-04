import { JupyterReactTheme, useJupyter } from "@datalayer/jupyter-react/core";
import { Notebook } from "@datalayer/jupyter-react/notebook";
import { FileBrowser } from "@datalayer/jupyter-react";

const JUPYTER_URL = import.meta.env.VITE_JUPYTER_URL ?? "http://127.0.0.1:8888";
const JUPYTER_TOKEN = import.meta.env.VITE_JUPYTER_TOKEN ?? "portfolio-dev-token";

function EmbeddedNotebook() {
  const { serviceManager, defaultKernel, kernelIsLoading } = useJupyter({
    jupyterServerUrl: JUPYTER_URL,
    jupyterServerToken: JUPYTER_TOKEN,
    startDefaultKernel: true,
    terminals: false,
    collaborative: false,
  });

  if (kernelIsLoading || !serviceManager || !defaultKernel) {
    return <div className="spinner">Connecting to Jupyter kernel...</div>;
  }

  return (
    <div className="scratchpad">
      <aside className="scratchpad-files" aria-label="Local data and notebooks">
        <FileBrowser serviceManager={serviceManager} />
      </aside>
      <div className="scratchpad-notebook">
        <Notebook
          id="portfolio-manager-notebook"
          path="notebooks/scratch.ipynb"
          serviceManager={serviceManager}
          kernel={defaultKernel}
          height="680px"
        />
      </div>
    </div>
  );
}

export default function NotebookTab() {
  return (
    <div className="panel">
      <h2>Notebook - live kernel in your venv</h2>
      <p className="muted">
        Start the local Jupyter backend with <code>python scripts/run_jupyter_server.py</code>.
        Cells run in the project environment, so notebooks can <code>import core</code> and use
        the cached data layer.
      </p>
      <div className="callout">
        This is a live code-execution surface in your local venv. Keep the server bound to
        localhost.
      </div>
      <div style={{ marginTop: 14 }}>
        <JupyterReactTheme>
          <EmbeddedNotebook />
        </JupyterReactTheme>
      </div>
    </div>
  );
}
