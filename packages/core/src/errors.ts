/** Caller supplied a value that is outside the game's rules; rejected before any state changes. */
export class ValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ValidationError";
  }
}
