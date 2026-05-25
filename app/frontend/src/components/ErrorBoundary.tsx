import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children: ReactNode;
  fallback?: (message: string) => ReactNode;
}
interface State {
  error: Error | null;
}

/** Contains render/load failures so one broken tab can't take down the whole dashboard. */
export default class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error("Tab crashed:", error, info);
  }

  render(): ReactNode {
    if (this.state.error) {
      const msg = this.state.error.message;
      return this.props.fallback ? this.props.fallback(msg) : <div className="error">{msg}</div>;
    }
    return this.props.children;
  }
}
