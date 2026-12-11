# Generate the reference .ext files in the current directory with the matched deck.
drc off
scalegrid 1 2
extract style ngspice()
extract do capacitance
extract do coupling
extract no resistance

# After scalegrid, one internal unit is 5 nm. A and B span 9 µm in y.
proc plate {name width_nm left_nm right_nm} {
    load plate_${width_nm}_$name
    set width [expr {$width_nm / 5}]
    box values 0i 0i ${width}i 1800i
    paint metal1
    box values 10i 50i 10i 50i
    label A center metal1

    set left [expr {$left_nm / 5}]
    set right [expr {$right_nm / 5}]
    box values ${left}i 0i ${right}i 1800i
    paint metal2
    set label_x [expr {$left + 20}]
    box values ${label_x}i 1750i ${label_x}i 1750i
    label B center metal2
    extract all
}

foreach {width shift} {1000 540 3000 200 6000 540} {
    plate aligned $width 0 $width
    plate extended $width 0 [expr {$width + $shift}]
    plate retracted $width 0 [expr {$width - $shift}]
    plate translated $width $shift [expr {$width + $shift}]
    plate mirrored $width [expr {-$shift}] [expr {$width - $shift}]
}
plate translated_5nm 3000 5 3005
plate mirrored_5nm 3000 -5 2995
quit -noprompt
