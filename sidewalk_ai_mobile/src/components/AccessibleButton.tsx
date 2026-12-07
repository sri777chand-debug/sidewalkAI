import React from 'react';
import {
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
  ViewStyle,
} from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { Colors, Spacing, TouchTargets, Typography } from '../theme/theme';
import { useAppSettings } from '../context/SettingsContext';

export type ButtonVariant = 'primary' | 'secondary' | 'danger' | 'outline';

interface AccessibleButtonProps {
  title: string;
  subtitle?: string;
  iconName?: keyof typeof Ionicons.glyphMap;
  variant?: ButtonVariant;
  onPress: () => void;
  disabled?: boolean;
  accessibilityHint?: string;
  style?: ViewStyle;
  large?: boolean;
}

export const AccessibleButton: React.FC<AccessibleButtonProps> = ({
  title,
  subtitle,
  iconName,
  variant = 'primary',
  onPress,
  disabled = false,
  accessibilityHint,
  style,
  large = false,
}) => {
  const { settings, fontScale } = useAppSettings();

  const backgroundColor =
    variant === 'primary'
      ? Colors.whiteButtonBg
      : variant === 'danger'
        ? Colors.criticalBg
        : variant === 'secondary'
          ? Colors.surfaceElevated
          : Colors.surface;

  const textColor =
    variant === 'primary' ? Colors.whiteButtonText : Colors.textPrimary;

  const borderColor =
    variant === 'danger'
      ? Colors.criticalBorder
      : variant === 'primary'
        ? Colors.accentCyan
        : settings.highContrastBorders
          ? Colors.accentCyan
          : Colors.surfaceBorder;

  return (
    <TouchableOpacity
      accessible
      accessibilityRole="button"
      accessibilityLabel={subtitle ? `${title}. ${subtitle}` : title}
      accessibilityHint={accessibilityHint}
      accessibilityState={{ disabled }}
      activeOpacity={0.85}
      disabled={disabled}
      onPress={onPress}
      style={[
        styles.button,
        {
          backgroundColor,
          borderColor,
          borderWidth: settings.highContrastBorders ? 2 : 1,
          minHeight: large
            ? TouchTargets.largeButtonHeight
            : TouchTargets.minButtonHeight,
          opacity: disabled ? 0.5 : 1,
        },
        style,
      ]}
    >
      <View style={styles.row}>
        {iconName ? (
          <Ionicons
            name={iconName}
            size={26}
            color={textColor}
            style={styles.icon}
          />
        ) : null}
        <View style={styles.textWrap}>
          <Text
            style={[
              styles.title,
              {
                color: textColor,
                fontSize: Typography.buttonLabel * fontScale,
              },
            ]}
          >
            {title}
          </Text>
          {subtitle ? (
            <Text
              style={[
                styles.subtitle,
                {
                  color:
                    variant === 'primary' ? '#1E3A5F' : Colors.textSecondary,
                  fontSize: Typography.caption * fontScale,
                },
              ]}
            >
              {subtitle}
            </Text>
          ) : null}
        </View>
      </View>
    </TouchableOpacity>
  );
};

const styles = StyleSheet.create({
  button: {
    borderRadius: TouchTargets.borderRadius,
    paddingHorizontal: Spacing.md,
    paddingVertical: Spacing.sm,
    justifyContent: 'center',
  },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  icon: {
    marginRight: Spacing.sm,
  },
  textWrap: {
    flex: 1,
  },
  title: {
    fontWeight: '700',
    letterSpacing: 0.2,
  },
  subtitle: {
    marginTop: 2,
    fontWeight: '500',
  },
});

