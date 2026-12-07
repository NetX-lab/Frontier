import { useCallback, useEffect, useRef, useState } from "react";

export function useUrlQueryState<T extends Record<string, string>>(
  defaults: T,
): [T, (patch: Partial<T>) => void, () => void] {
  const defaultsRef = useRef(defaults);

  const readFromUrl = useCallback((): T => {
    const params =
      typeof window !== "undefined"
        ? new URLSearchParams(window.location.search)
        : new URLSearchParams();
    const next = { ...defaultsRef.current };
    for (const key of Object.keys(defaultsRef.current) as Array<keyof T>) {
      const value = params.get(String(key));
      if (value !== null) {
        next[key] = value as T[keyof T];
      }
    }
    return next;
  }, []);

  const [state, setState] = useState<T>(readFromUrl);

  const syncToUrl = useCallback((next: T) => {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    for (const key of Object.keys(defaultsRef.current) as Array<keyof T>) {
      const val = next[key];
      const def = defaultsRef.current[key];
      if (!val || val === def) {
        params.delete(String(key));
      } else {
        params.set(String(key), val);
      }
    }
    const qs = params.toString();
    const target = `${window.location.pathname}${qs ? `?${qs}` : ""}${window.location.hash}`;
    window.history.replaceState({}, "", target);
  }, []);

  const updateState = useCallback(
    (patch: Partial<T>) => {
      setState((prev) => {
        const next = { ...prev, ...patch };
        syncToUrl(next);
        return next;
      });
    },
    [syncToUrl],
  );

  const resetState = useCallback(() => {
    const next = { ...defaultsRef.current };
    setState(next);
    syncToUrl(next);
  }, [syncToUrl]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const onPopState = () => setState(readFromUrl());
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [readFromUrl]);

  return [state, updateState, resetState];
}
