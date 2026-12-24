import type {
  WorkerMethod,
  WorkerRequest,
  WorkerRequestMap,
  WorkerResponse,
  WorkerResponseMap,
} from './types';

export class PoseWorkerClient {
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<
    number,
    { resolve: (v: unknown) => void; reject: (e: Error) => void }
  >();

  constructor() {
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), {
      type: 'module',
    });
    this.worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      const entry = this.pending.get(msg.id);
      if (!entry) return;
      this.pending.delete(msg.id);
      if (msg.ok) {
        entry.resolve(msg.result);
      } else {
        entry.reject(new Error(msg.error ?? 'Worker error'));
      }
    };
    this.worker.onerror = (event) => {
      const err = new Error(event.message || 'Worker crashed');
      for (const [, entry] of this.pending) {
        entry.reject(err);
      }
      this.pending.clear();
    };
  }

  call<M extends WorkerMethod>(
    method: M,
    payload: WorkerRequestMap[M],
    transfer?: Transferable[],
  ): Promise<WorkerResponseMap[M]> {
    const id = this.nextId++;
    const req: WorkerRequest<M> = { id, method, payload };
    return new Promise<WorkerResponseMap[M]>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (v: unknown) => void,
        reject,
      });
      if (transfer && transfer.length > 0) {
        this.worker.postMessage(req, transfer);
      } else {
        this.worker.postMessage(req);
      }
    });
  }

  terminate(): void {
    this.worker.terminate();
    this.pending.clear();
  }
}
