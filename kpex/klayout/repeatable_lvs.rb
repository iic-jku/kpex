#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024-2026 Martin Jan Köhler and Harald Pretl
# Johannes Kepler University, Institute for Integrated Circuits.
#
# This file is part of KPEX 
# (see https://github.com/iic-jku/kpex).
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
# SPDX-License-Identifier: GPL-3.0-or-later
# --------------------------------------------------------------------------------
#

# Passed to KLayout with -rm, before the LVS script: the same inputs give the same LVS database.
#
# The LVS database lists the layers by their index, and the nets and devices partly follow it.
# KLayout reuses the index of an unused temporary layer once Ruby's garbage collector has released it.
# KLayout's DRC engine starts a collection only if 0.5 s have passed since the last one, so that the
# indexes depend on the load of the machine. With this setting, it starts one before every operation.
#
#     NOTE: the engine compares it with true, which a string is not (-rd drc_force_gc=true)
#
# See https://github.com/KLayout/klayout/issues/2591
$drc_force_gc = true

# A full collection takes 8 ms, which adds 7 to 10 s to an LVS run of more than 1,000 operations.
# A minor one takes 0.3 ms. It releases temporary layers, but not those the script has used for several operations
GC.singleton_class.prepend(Module.new do
  def start(**options)
    super(full_mark: false, **options)
  end
end)
