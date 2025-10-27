#!/usr/bin/env python3
"""
imgcrypt.py

Simple image encrypt/decrypt using:
 - permutation (pixel shuffling) based on a password-derived seed
 - XOR keystream (password-derived) applied to pixel bytes

Usage:
    python imgcrypt.py encrypt  input.png out.enc.png  "password"
    python imgcrypt.py decrypt input.enc.png out.dec.png  "password"
"""

import sys
import hashlib
import numpy as np
from PIL import Image
import os
import argparse
import secrets
import struct
import math

# ---------- Utility functions ----------
def password_to_seed(password: str) -> int:
    """Derive a consistent integer seed from password using SHA-256."""
    h = hashlib.sha256(password.encode('utf-8')).digest()
    # take first 8 bytes -> 64-bit integer
    return int.from_bytes(h[:8], 'big')%(2**32)

def password_to_keystream(password: str, length: int) -> bytes:
    """
    Produce a keystream of `length` bytes from password using iterative SHA-256.
    This is NOT a cryptographically secure KDF for high-security use, but OK for demo.
    """
    out = bytearray()
    counter = 0
    # keep hashing (password || counter) to produce stream
    while len(out) < length:
        m = hashlib.sha256()
        m.update(password.encode('utf-8'))
        m.update(counter.to_bytes(4, 'big'))
        out.extend(m.digest())
        counter += 1
    return bytes(out[:length])

# ---------- Core encryption / decryption ----------
def encrypt_image(img: Image.Image, password: str, encrypt_alpha: bool=False) -> Image.Image:
    """
    Encrypt an image and return a new PIL Image.
    Steps:
      1. Convert to numpy array (H x W x C)
      2. Optionally separate alpha
      3. Flatten pixels, apply permutation based on password seed
      4. XOR pixel bytes with keystream
      5. Reshape and return image
    """
    arr = np.array(img)
    orig_shape = arr.shape  # (H, W, C) or (H, W)
    mode = img.mode

    # Ensure we have at least 3D array: (H, W, C)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]  # grayscale -> shape (H, W, 1)

    H, W, C = arr.shape

    # If image has alpha and we want to preserve it: separate it
    alpha = None
    if C == 4:
        if not encrypt_alpha:
            alpha = arr[..., 3].copy()
            arr = arr[..., :3]
            C = 3

    # Flatten pixel bytes (row-major)
    flat = arr.reshape(-1, C).astype(np.uint8)  # shape (N_pixels, channels)
    N = flat.shape[0]

    # Permutation step: generate permutation using RNG seeded from password
    seed = password_to_seed(password)
    rng = np.random.RandomState(seed)  # deterministic
    perm = rng.permutation(N)

    # Apply permutation (shuffle pixels)
    shuffled = flat[perm]

    # XOR keystream across the bytes of pixels
    total_bytes = shuffled.size  # N * C
    keystream = password_to_keystream(password + "xor", total_bytes)
    ks_arr = np.frombuffer(keystream, dtype=np.uint8).reshape(N, C)

    xored = np.bitwise_xor(shuffled, ks_arr)

    # Put back to original order? No — for encryption we store permutation info implicitly via key.
    # For decryption we regenerate same permutation and reverse it.
    encrypted_flat = xored

    encrypted = encrypted_flat.reshape(H, W, C)

    # Attach alpha again if needed
    if alpha is not None:
        encrypted = np.dstack((encrypted, alpha))

    # If original was single channel, convert back
    if orig_shape and len(orig_shape) == 2:
        encrypted = encrypted.reshape(H, W)

    return Image.fromarray(encrypted, mode=mode)

def decrypt_image(img: Image.Image, password: str, encrypt_alpha: bool=False) -> Image.Image:
    """
    Reverse the encryption steps:
     1. Separate alpha if preserved
     2. Flatten, regenerate keystream, XOR to undo
     3. Reverse permutation
    """
    arr = np.array(img)
    orig_shape = arr.shape
    mode = img.mode

    if arr.ndim == 2:
        arr = arr[..., np.newaxis]

    H, W, C = arr.shape

    alpha = None
    if C == 4:
        if not encrypt_alpha:
            alpha = arr[..., 3].copy()
            arr = arr[..., :3]
            C = 3

    flat = arr.reshape(-1, C).astype(np.uint8)
    N = flat.shape[0]

    # Regenerate keystream and permutation
    seed = password_to_seed(password)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(N)

    total_bytes = N * C
    keystream = password_to_keystream(password + "xor", total_bytes)
    ks_arr = np.frombuffer(keystream, dtype=np.uint8).reshape(N, C)

    # Undo XOR
    xored_back = np.bitwise_xor(flat, ks_arr)

    # Now reverse permutation: xored_back currently corresponds to shuffled order.
    # We need to place them back to original positions.
    # If during encryption: shuffled = flat[perm]
    # So decrypted_flat[perm] = shuffled  => decrypted_flat = inverse_perm apply to shuffled
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(N)

    original_flat = np.empty_like(xored_back)
    original_flat[inv_perm] = xored_back

    original = original_flat.reshape(H, W, C)

    if alpha is not None:
        original = np.dstack((original, alpha))

    if orig_shape and len(orig_shape) == 2:
        original = original.reshape(H, W)

    return Image.fromarray(original, mode=mode)


# ---------- Command-line interface ----------
def parse_args():
    p = argparse.ArgumentParser(description="Simple image encrypt/decrypt via pixel manipulation.")
    p.add_argument("action", choices=["encrypt", "decrypt"], help="encrypt or decrypt")
    p.add_argument("input", help="input image path")
    p.add_argument("output", help="output image path")
    p.add_argument("password", help="password (use quotes if it contains spaces)")
    p.add_argument("--alpha", action="store_true",
                   help="also encrypt alpha channel (by default alpha is preserved)")
    return p.parse_args()

def main():
    args = parse_args()
    if not os.path.isfile(args.input):
        print("Input file not found:", args.input)
        sys.exit(2)

    try:
        img = Image.open(args.input).convert("RGBA")  # use RGBA to keep alpha if present
    except Exception as e:
        print("Failed to open image:", e)
        sys.exit(3)

    if args.action == "encrypt":
        out_img = encrypt_image(img, args.password, encrypt_alpha=args.alpha)
    else:
        out_img = decrypt_image(img, args.password, encrypt_alpha=args.alpha)

    # Preserve original format when possible (extension)
    try:
        if out_img.mode == "RGBA":
          out_img = out_img.convert("RGB")
        out_img.save(args.output)
        print(f"{args.action.capitalize()}ion done -> {args.output}")
    except Exception as e:
        print("Failed to save output image:", e)
        sys.exit(4)

if __name__ == "__main__":
    main()