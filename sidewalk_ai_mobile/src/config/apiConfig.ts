/**
 * Configurable Backend API URL for Android device <-> Flask backend communication.
 *
 * IMPORTANT: Do NOT hardcode `localhost` or `127.0.0.1` for physical Android devices.
 * Set `EXPO_PUBLIC_BACKEND_URL` (e.g., http://192.168.1.42:5000) or update
 * the URL at runtime via AsyncStorage from the Accessibility Map screen.
 */

import AsyncStorage from '@react-native-async-storage/async-storage';

const BACKEND_URL_KEY = '@sidewalk_ai/backend_url_v1';

export const DEFAULT_BACKEND_URL =
  process.env.EXPO_PUBLIC_BACKEND_URL ?? 'http://192.168.1.100:5000';

export async function getBackendBaseUrl(): Promise<string> {
  try {
    const saved = await AsyncStorage.getItem(BACKEND_URL_KEY);
    if (saved && saved.trim()) {
      return saved.trim().replace(/\/+$/, '');
    }
  } catch {
    // Fallback to environment/default URL
  }
  return DEFAULT_BACKEND_URL.replace(/\/+$/, '');
}

export async function setBackendBaseUrl(url: string): Promise<string> {
  const normalized = url.trim().replace(/\/+$/, '');
  await AsyncStorage.setItem(BACKEND_URL_KEY, normalized);
  return normalized;
}

