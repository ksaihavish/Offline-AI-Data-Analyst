/* Polls /healthz so the UI can degrade to a meta-only experience when offline.
 * Polls quickly until the first success (so a slightly slower backend startup
 * doesn't leave the UI stuck on "offline"), then settles to a slow heartbeat. */

import { useEffect, useState } from 'react';

import { checkHealth } from '../services/api';
import type { HealthResponse } from '../types';

export function useHealth(steadyMs = 15000, startupMs = 1500) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [reachable, setReachable] = useState(true);

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout>;

    const tick = async () => {
      let ok = false;
      try {
        const h = await checkHealth();
        if (active) {
          setHealth(h);
          setReachable(true);
        }
        ok = true;
      } catch {
        if (active) setReachable(false);
      }
      if (active) timer = setTimeout(tick, ok ? steadyMs : startupMs);
    };

    tick();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [steadyMs, startupMs]);

  const modelOffline = !reachable || (health != null && !health.model_available);
  return { health, reachable, modelOffline };
}
