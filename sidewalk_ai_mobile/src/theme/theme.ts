/**
 * Accessible Dark Blue & White Theme for Sidewalk AI – Smart Accessibility Assistant.
 * Designed for high contrast, large touch targets, and clear legibility for
 * visually impaired users.
 */

export const Colors = {
  // Primary dark blue surfaces
  background: '#061325',
  surface: '#0B1F3A',
  surfaceElevated: '#122B4D',
  surfaceBorder: '#2A4B7C',

  // High-contrast white & light blue foregrounds
  textPrimary: '#FFFFFF',
  textSecondary: '#D6E4F5',
  textMuted: '#9FB6D4',

  // Brand & action accents
  primaryBlue: '#1D4ED8',
  primaryBlueBright: '#3B82F6',
  accentCyan: '#38BDF8',
  whiteButtonBg: '#FFFFFF',
  whiteButtonText: '#061325',

  // Semantic warning & status colors
  criticalBg: '#7F1D1D',
  criticalBorder: '#F87171',
  warningBg: '#78350F',
  warningBorder: '#FBBF24',
  safeBg: '#064E3B',
  safeBorder: '#34D399',
  mockBadgeBg: '#312E81',
  mockBadgeBorder: '#A5B4FC',
} as const;

export const Spacing = {
  xs: 6,
  sm: 12,
  md: 16,
  lg: 24,
  xl: 32,
} as const;

export const Typography = {
  appTitle: 28,
  screenTitle: 24,
  sectionTitle: 20,
  bodyLarge: 18,
  body: 16,
  caption: 14,
  buttonLabel: 19,
} as const;

export const TouchTargets = {
  minButtonHeight: 62,
  largeButtonHeight: 74,
  borderRadius: 14,
} as const;

